#!/usr/bin/env python3
"""
EPGSR 权重计算入口。

两种模式：
  1) 从已有 val_vqa_result.json 加载 badcases（不需 GPU）：
     python agent/compute_weights.py --task rad \\
       --val_result_file <val_vqa_result.json> --val_anno <validation.json> \\
       --save_weights weights_rad.pt

  2) 加载模型重新在验证集推理（需 GPU）：
     python agent/compute_weights.py --config train_configs/rad.yaml --task rad \\
       --num_badcases 50 --save_weights weights_rad.pt
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from agent.data import (
    load_train_data, load_val_data, load_badcases_from_result, is_badcase,
)
from agent.epgsr import EPGSR
from agent.translate import expand_badcases_with_translation


# ── 模型推理封装（薄层） ─────────────────────────────────────
class _ModelInferenceWrapper:
    def __init__(self, vlm_model, max_new_tokens=20, temperature=0.1):
        self.model = vlm_model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._device = next(vlm_model.parameters()).device

    def eval(self):
        self.model.eval()

    def predict(self, image_path, question):
        instruction = "<Img><ImageHere></Img> [vqa] Based on the image, respond to this question with a short answer: {}"
        with torch.no_grad():
            answers = self.model.generate(
                texts=[instruction.format(question)],
                image_path=[image_path],
                num_beams=1, max_new_tokens=self.max_new_tokens,
                min_length=1, temperature=self.temperature, do_sample=True,
            )
        return answers[0].strip() if answers else ""


# ── 从模型推理收集 badcases ──────────────────────────────────
def _collect_badcases_from_model(model, val_dataset, num_badcases):
    model.eval()
    badcases = []
    for i in range(min(num_badcases * 2, len(val_dataset))):
        data = val_dataset[i]
        pred = model.predict(data['image'], data['question'])
        gt = data['answer']
        if is_badcase(pred, gt, data.get('answer_type', 'CLOSED')):
            badcases.append((data['question'], pred, gt))
            if len(badcases) >= num_badcases:
                break
    return badcases


# ── 主入口 ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="EPGSR 权重计算")
    parser.add_argument("--task", choices=["rad", "slake"], default="rad")
    parser.add_argument("--val_result_file", help="验证集推理结果 JSON（离线模式）")
    parser.add_argument("--val_anno", help="验证集标注 JSON（离线模式）")
    parser.add_argument("--config", help="训练 YAML（在线推理模式）")
    parser.add_argument("--ckpt", help="覆盖 config 中的 checkpoint")
    parser.add_argument("--num_badcases", type=int, default=50)
    parser.add_argument("--max_badcases", type=int, help="离线模式下截取 badcase 数量")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_weights", required=True, help="权重输出路径")
    parser.add_argument("--weight-lambda", dest="weight_lambda", type=float, default=5.0)
    parser.add_argument("--no-bilingual", action="store_true", help="SLAKE 禁用双语扩展")
    args = parser.parse_args()

    # ── 1. 收集 badcases ──
    use_result_file = args.val_result_file and args.val_anno and \
        os.path.isfile(args.val_result_file) and os.path.isfile(args.val_anno)

    if use_result_file:
        print("模式: 离线（从 val_vqa_result.json 加载 badcases）")
        badcases = load_badcases_from_result(args.val_result_file, args.val_anno, args.task)
        if args.max_badcases:
            badcases = badcases[:args.max_badcases]
        print(f"验证集 badcases: {len(badcases)}")
    else:
        if not args.config:
            raise SystemExit("需提供 --config（在线模式）或 --val_result_file + --val_anno（离线模式）")
        print("模式: 在线（加载模型重新推理）")

        import medpe_vqa.tasks as tasks
        from medpe_vqa.common.config import Config
        import medpe_vqa.datasets.builders  # noqa
        import medpe_vqa.models             # noqa
        import medpe_vqa.processors         # noqa

        cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
        cfg = Config(argparse.Namespace(cfg_path=cfg_path, options=None))
        if args.ckpt:
            cfg.config.model.ckpt = args.ckpt
        task = tasks.setup_task(cfg)
        model = task.build_model(cfg).to(args.device)
        model.eval()

        train_data = load_train_data(args.task)
        val_data = load_val_data(args.task)
        print(f"训练集: {len(train_data)}, 验证集: {len(val_data)}")

        wrapper = _ModelInferenceWrapper(model)
        badcases = _collect_badcases_from_model(wrapper, val_data, args.num_badcases)
        print(f"验证集 badcases: {len(badcases)}")

    if len(badcases) == 0:
        print("警告: 未发现 badcase，权重将保持全 1。")

    # ── 2. SLAKE 双语扩展 ──
    if args.task == "slake" and badcases and not args.no_bilingual:
        print("SLAKE 双语扩展：翻译 badcase...")
        badcases = expand_badcases_with_translation(badcases)

    # ── 3. EPGSR 权重计算 ──
    train_data = load_train_data(args.task)
    print(f"训练集样本数: {len(train_data)}")

    epgsr = EPGSR(train_data, task=args.task, weight_lambda=args.weight_lambda)
    patterns = epgsr.diagnose_badcases(badcases)
    epgsr.compute_weights(patterns)

    # ── 4. 保存权重 ──
    save_path = args.save_weights
    if not os.path.isabs(save_path):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        save_path = os.path.join(WEIGHTS_DIR, os.path.basename(save_path))
    epgsr.save_weights(save_path)
    print(f"完成。用法: python agent/train_weighted.py --cfg-path ... --weights-file {save_path}")


if __name__ == "__main__":
    main()
