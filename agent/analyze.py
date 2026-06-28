#!/usr/bin/env python3
"""
论文用：EPGSR 权重分析脚本
输出: 1) 高权重样本占比  2) Top-k 高权重样本  3) 权重分布图

用法: python agent/analyze.py --weights-file weights_rad.pt --task rad --top 10
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import numpy as np
import torch

from agent.data import load_train_data, load_badcases_from_result


def main():
    parser = argparse.ArgumentParser(description="EPGSR 权重分析")
    parser.add_argument("--weights-file", default="weights_rad.pt")
    parser.add_argument("--task", choices=["rad", "slake"], default="rad")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--val-result", default=None, help="验证集推理结果 JSON（可选）")
    parser.add_argument("--val-anno", default="", help="验证集标注 JSON")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    # 权重路径
    wpath = args.weights_file
    if not os.path.isabs(wpath):
        cand = os.path.join(os.path.dirname(__file__), "weights", os.path.basename(wpath))
        wpath = cand if os.path.isfile(cand) else wpath
    if not os.path.isfile(wpath):
        print(f"未找到权重文件: {wpath}")
        sys.exit(1)

    weights = torch.load(wpath, map_location="cpu")
    if isinstance(weights, torch.Tensor):
        weights = weights.tolist()
    weights = np.array(weights)
    n = len(weights)

    # 训练集
    train_data = load_train_data(args.task)
    if len(train_data) != n:
        print(f"权重数量 {n} ≠ 训练集 {len(train_data)}")
        sys.exit(1)

    out_dir = args.output_dir or os.path.join(os.path.dirname(__file__), "weights_analysis")
    os.makedirs(out_dir, exist_ok=True)

    # ========== 1. 统计 ==========
    w_min, w_max = float(weights.min()), float(weights.max())
    w_mean = float(weights.mean())
    w_median = float(np.median(weights))
    w_std = float(weights.std())
    p75 = float(np.percentile(weights, 75))
    p90 = float(np.percentile(weights, 90))

    stats = {
        "total": n, "min": round(w_min, 4), "max": round(w_max, 4),
        "mean": round(w_mean, 4), "median": round(w_median, 4), "std": round(w_std, 4),
        "p75": round(p75, 4), "p90": round(p90, 4),
        "above_mean": int(np.sum(weights > w_mean)),
        "above_p75": int(np.sum(weights > p75)),
        "above_p90": int(np.sum(weights > p90)),
        "above_baseline": int(np.sum(weights > 1.01)),
    }

    print("\n" + "=" * 60)
    print("EPGSR 权重分析")
    print("=" * 60)
    print(f"总样本: {n}  |  范围: [{w_min:.2f}, {w_max:.2f}]")
    print(f"均值: {w_mean:.2f}  中位数: {w_median:.2f}  标准差: {w_std:.2f}")
    print(f"P75: {p75:.2f}  P90: {p90:.2f}")
    print(f"权重 > 均值: {stats['above_mean']} ({100*stats['above_mean']/n:.1f}%)")
    print(f"权重 > P75:  {stats['above_p75']} ({100*stats['above_p75']/n:.1f}%)")
    print(f"权重 > P90:  {stats['above_p90']} ({100*stats['above_p90']/n:.1f}%)")

    # ========== 2. Top-k ==========
    idx_sorted = np.argsort(weights)[::-1]
    print(f"\nTop-{args.top} 高权重训练样本:")
    for rank, idx in enumerate(idx_sorted[:args.top], 1):
        q = train_data[idx]["question"][:70]
        a = train_data[idx]["answer"]
        print(f"  [{rank}] w={weights[idx]:.4f}  Q: {q}  A: {a}")

    # 保存
    out_json = os.path.join(out_dir, "weight_stats.json")
    rows = [{"rank": i+1, "index": int(idx), "weight": round(float(weights[idx]), 4),
             "question": train_data[idx]["question"], "answer": train_data[idx]["answer"]}
            for i, idx in enumerate(idx_sorted[:args.top])]
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "top_k": rows}, f, ensure_ascii=False, indent=2)
    print(f"\n已保存: {out_json}")

    # ========== 3. 分布图 ==========
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.hist(weights, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
        ax1.axvline(w_mean, color="red", linestyle="--", linewidth=2, label=f"mean={w_mean:.2f}")
        ax1.axvline(p75, color="orange", linestyle=":", linewidth=1.5, label=f"P75={p75:.2f}")
        ax1.set_xlabel("Sample Weight")
        ax1.set_ylabel("Count")
        ax1.set_title("EPGSR Weight Distribution")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        sorted_w = np.sort(weights)[::-1]
        cumsum = np.cumsum(sorted_w)
        ax2.plot(np.arange(1, n + 1), cumsum / cumsum[-1] * 100, color="steelblue", linewidth=2)
        ax2.set_xlabel("Sample Rank (descending weight)")
        ax2.set_ylabel("Cumulative Weight (%)")
        ax2.set_title("Cumulative Weight Distribution")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out_png = os.path.join(out_dir, "weight_distribution.png")
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"分布图已保存: {out_png}")
    except Exception as e:
        print(f"绘图失败: {e}")


if __name__ == "__main__":
    main()
