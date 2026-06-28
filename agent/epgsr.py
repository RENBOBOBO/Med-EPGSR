"""
EPGSR: Error-Pattern-Guided Sample Reweighting
论文中的 Med-EPGSR 框架核心算法。

Pipeline:
  1. 验证集推理 → 收集错误样本
  2. LLM 诊断 → 归纳错误模式 (error patterns)
  3. 嵌入向量化 → 语义相似度匹配
  4. 权重计算: w_i = 1 + λ × max_j(Sim_ij)
"""
import os
import numpy as np
import torch
from openai import OpenAI

# ── Qwen API 配置 ────────────────────────────────────────────
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "")
if not QWEN_API_KEY:
    raise RuntimeError("Please set QWEN_API_KEY environment variable")

_client = OpenAI(
    api_key=QWEN_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

EMBEDDING_MODEL = "text-embedding-v4"
EMBEDDING_DIM = 1024
EMBEDDING_BATCH_SIZE = 10


# ── Qwen Embedding 封装 ──────────────────────────────────────
class QwenEmbedding:
    def __init__(self, model=EMBEDDING_MODEL, dimensions=EMBEDDING_DIM):
        self.model = model
        self.dimensions = dimensions

    def encode(self, texts, show_progress_bar=False):
        if isinstance(texts, str):
            texts = [texts]
        all_embeddings = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start:start + EMBEDDING_BATCH_SIZE]
            resp = _client.embeddings.create(
                model=self.model, input=batch,
                dimensions=self.dimensions, encoding_format="float",
            )
            all_embeddings.extend([item.embedding for item in resp.data])
            if show_progress_bar and len(texts) > EMBEDDING_BATCH_SIZE:
                done = min(start + EMBEDDING_BATCH_SIZE, len(texts))
                print(f"\r  embedding {done}/{len(texts)}", end="", flush=True)
        if show_progress_bar and len(texts) > EMBEDDING_BATCH_SIZE:
            print()
        return np.array(all_embeddings, dtype=np.float32)


_embedding_model = QwenEmbedding()


# ── EPGSR 核心类 ─────────────────────────────────────────────
class EPGSR:
    """Error-Pattern-Guided Sample Reweighting"""

    # LLM 诊断提示词
    _PROMPT_RAD = """You are a senior radiologist. Diagnose a Med-VQA model error on VQA-RAD (English radiology QA).

【Case】
Question: {question}
Model prediction: {pred}
Ground truth: {gt}

【Task】
1. Analyze why the model failed (anatomy, disease attribute, modality, organ, etc.).
2. Generate error pattern keywords for finding similar training samples.

【Output format】Strictly follow:
Analysis: [one short sentence]
Pattern: [2-4 key terms or synonyms, e.g. cardiac silhouette, heart size, cardiomegaly]

Pattern must be under 50 words. No extra text."""

    _PROMPT_SLAKE = """You are a senior medical imaging expert diagnosing Med-VQA model errors on SLAKE.

[Clinical Case]
问题: {question}
模型预测: {pred}
标准答案: {gt}

[Task]
1. Analyze the error cause (imaging modality, organ presence, anatomical location, disease attributes, etc.).
2. Generate error pattern keywords for finding similar training samples.

[Output Format] Strictly follow these two lines:
Analysis: [one sentence describing the error cause]
Pattern: [2-4 keywords or CN/EN synonyms, e.g., liver/肝脏, pneumoperitoneum/气腹]

Pattern must be under 50 words."""

    def __init__(self, train_dataset, task="rad", weight_lambda=5.0):
        """
        Args:
            train_dataset: list of dicts with 'question' and 'answer' keys
            task: "rad" (VQA-RAD) or "slake" (SLAKE)
            weight_lambda: λ in w_i = 1 + λ × Sim_i
        """
        self.train_dataset = train_dataset
        self.task = task
        self.weight_lambda = weight_lambda
        self.sample_weights = np.ones(len(train_dataset))

    # ── 错误模式归纳 ─────────────────────────────────────────
    def diagnose_error(self, question, pred, gt):
        """调用 LLM 诊断单条错误，返回 Analysis + Pattern"""
        if self.task == "slake":
            prompt = self._PROMPT_SLAKE.format(question=question, pred=pred, gt=gt)
            system = "You are a rigorous medical AI diagnostic expert."
        else:
            prompt = self._PROMPT_RAD.format(question=question, pred=pred, gt=gt)
            system = "You are a rigorous medical AI diagnostic expert."

        try:
            resp = _client.chat.completions.create(
                model="qwen-max",
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=120,
            )
            raw = (resp.choices[0].message.content or "").strip()
            words = raw.split()
            return " ".join(words[:100]) if len(words) > 100 else raw
        except Exception as e:
            print(f"  API 调用失败: {e}")
            return ""

    @staticmethod
    def _extract_pattern(raw):
        """从 LLM 回复中提取 Pattern 部分（用于向量化）"""
        raw = (raw or "").strip()
        for marker in ["模式:", "Pattern:"]:
            if marker in raw:
                idx = raw.find(marker) + len(marker)
                part = raw[idx:].strip()
                part = part.split("\n")[0].strip()
                if len(part) > 5:
                    return part
        # fallback: 取最后一行（通常 Pattern 在末尾），避免分析文字混入
        if "\n" in raw:
            last = raw.split("\n")[-1].strip()
            if len(last) > 3:
                return last
        return raw

    # ── 训练样本诊断 ─────────────────────────────────────────
    def diagnose_badcases(self, badcases):
        """批量诊断错误样本 → 返回 error_patterns 列表"""
        patterns = []
        for i, (q, pred, gt) in enumerate(badcases):
            raw = self.diagnose_error(q, pred, gt)
            pattern = self._extract_pattern(raw)
            if pattern:
                patterns.append(pattern)
            if (i + 1) % 10 == 0 or i + 1 == len(badcases):
                print(f"  已诊断 {i + 1}/{len(badcases)}，有效模式 {len(patterns)}")
        return patterns

    # ── 权重计算 ─────────────────────────────────────────────
    def compute_weights(self, error_patterns):
        """根据错误模式计算训练样本权重"""
        if not error_patterns:
            return

        print(f"正在将 {len(error_patterns)} 条错误模式映射至 {len(self.train_dataset)} 条训练样本...")

        # 嵌入向量化
        pattern_emb = _embedding_model.encode(error_patterns)
        train_texts = [f"{d['question']} {d['answer']}" for d in self.train_dataset]
        train_emb = _embedding_model.encode(train_texts, show_progress_bar=True)

        # 余弦相似度
        t_train = torch.from_numpy(train_emb).float()
        t_pattern = torch.from_numpy(pattern_emb).float()
        t_train = t_train / (t_train.norm(dim=1, keepdim=True) + 1e-9)
        t_pattern = t_pattern / (t_pattern.norm(dim=1, keepdim=True) + 1e-9)
        max_sim = torch.max(t_train @ t_pattern.T, dim=1)[0].numpy()

        # w_i = 1 + λ × max_j(Sim_ij)
        self.sample_weights = 1.0 + max_sim * self.weight_lambda
        print(f"权重更新完成。范围 [{self.sample_weights.min():.2f}, {self.sample_weights.max():.2f}]，"
              f"均值 {self.sample_weights.mean():.2f}")

    def save_weights(self, path):
        torch.save(torch.tensor(self.sample_weights, dtype=torch.float32), path)
        print(f"权重已保存到 {path}")
