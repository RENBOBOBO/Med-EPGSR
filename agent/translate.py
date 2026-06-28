"""
SLAKE 双语扩展：将 badcase 翻译成另一种语言（中↔英），使错误模式覆盖中英文训练样本。
"""
import os
import re
from openai import OpenAI


def _client():
    api_key = os.environ.get("QWEN_API_KEY", "")
    if not api_key:
        raise RuntimeError("Please set QWEN_API_KEY environment variable")
    return OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")


def _cjk_ratio(text):
    cjk = re.compile(r"[一-鿿㐀-䶿豈-﫿]")
    count = len(cjk.findall(str(text)))
    total = len(str(text).replace(" ", ""))
    return count / total if total > 0 else 0


def _translate_triple(question, pred, gt, to_lang):
    """翻译 (question, pred, gt) 三元组"""
    cli = _client()
    if to_lang == "en":
        sys_msg = "You are a medical translation expert. Translate to English. Preserve medical terminology."
        user_msg = f"Translate to English. Return ONLY 3 lines, no labels:\nQuestion: {question}\nPrediction: {pred}\nGround truth: {gt}"
    else:
        sys_msg = "你是医学翻译专家。将以下内容翻译成中文。保留医学术语。"
        user_msg = f"翻译成中文。只返回3行：\nQuestion: {question}\nPrediction: {pred}\nGround truth: {gt}"

    try:
        resp = cli.chat.completions.create(
            model="qwen-max",
            messages=[{"role": "system", "content": sys_msg},
                      {"role": "user", "content": user_msg}],
            temperature=0.1, max_tokens=150,
        )
        raw = (resp.choices[0].message.content or "").strip()
        lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
        prefixes = ("question:", "prediction:", "ground truth:", "问题:", "预测:", "答案:", "q:", "p:", "gt:")

        def _strip(s):
            for p in prefixes:
                if s.lower().startswith(p):
                    return s[len(p):].strip()
            return s.strip()

        if len(lines) >= 3:
            return _strip(lines[0]), _strip(lines[1]), _strip(lines[2])
        return None
    except Exception as e:
        print(f"  翻译失败: {e}")
        return None


def expand_badcases_with_translation(badcases):
    """为每条 badcase 生成翻译版本，使数量翻倍"""
    expanded = list(badcases)
    n_added = 0
    for i, (q, p, gt) in enumerate(badcases):
        to_lang = "en" if _cjk_ratio(f"{q} {p} {gt}") > 0.3 else "zh"
        trans = _translate_triple(q, p, gt, to_lang)
        if trans:
            expanded.append(trans)
            n_added += 1
        if (i + 1) % 10 == 0:
            print(f"  已翻译 {i + 1}/{len(badcases)}，成功 {n_added}")
    print(f"SLAKE 双语扩展：原始 {len(badcases)} + 翻译 {n_added} = 共 {len(expanded)}")
    return expanded
