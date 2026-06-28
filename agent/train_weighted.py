#!/usr/bin/env python3
"""
EPGSR 加权增量训练。

前提：先运行 compute_weights.py 生成权重文件。

用法:
  单 GPU:  python agent/train_weighted.py --cfg-path train_configs/rad.yaml --weights-file weights_rad.pt --epochs 2
  多 GPU:  python -m torch.distributed.run --nproc_per_node=2 agent/train_weighted.py --cfg-path train_configs/rad.yaml --weights-file weights_rad.pt --epochs 2
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)


# ── DDP 加权采样器 ───────────────────────────────────────────
class DistributedWeightedSampler(Sampler):
    def __init__(self, weights, num_samples, rank, world_size, seed=0):
        self.partition_idx = list(range(rank, num_samples, world_size))
        self.partition_w = [weights[i] for i in self.partition_idx]
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.multinomial(
            torch.tensor(self.partition_w, dtype=torch.float32),
            len(self.partition_idx), replacement=True, generator=g,
        )
        for i in perm.tolist():
            yield self.partition_idx[i]

    def __len__(self):
        return len(self.partition_idx)


# ── 模块注册 ─────────────────────────────────────────────────
import medpe_vqa.tasks as tasks
from medpe_vqa.common.config import Config
from medpe_vqa.common.dist_utils import init_distributed_mode
from medpe_vqa.common.logger import setup_logger
from medpe_vqa.common.registry import registry
from medpe_vqa.common.utils import now
from medpe_vqa.datasets.datasets.dataloader_utils import IterLoader, PrefetchLoader
from medpe_vqa.common.optims import (  # noqa: F401
    LinearWarmupCosineLRScheduler, LinearWarmupStepLRScheduler,
)
from medpe_vqa.datasets.builders import *  # noqa
from medpe_vqa.models import *              # noqa
from medpe_vqa.processors import *          # noqa
from medpe_vqa.runners import *             # noqa
from medpe_vqa.tasks import *               # noqa


def parse_args():
    p = argparse.ArgumentParser(description="EPGSR 加权增量训练")
    p.add_argument("--cfg-path", required=True, help="Config YAML")
    p.add_argument("--weights-file", required=True, help="权重 .pt 文件")
    p.add_argument("--ckpt", default=None, help="覆盖 config 中的 checkpoint")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--multi-gpu", action="store_true")
    p.add_argument("--options", nargs="*", help="额外配置覆盖")
    return p.parse_args()


def main():
    args = parse_args()
    opts = list(args.options or [])
    if args.ckpt:
        opts.append(f"model.ckpt={args.ckpt}")
    if not args.multi_gpu:
        opts.extend(["run.distributed=False", "run.world_size=1"])
    opts.append(f"run.max_epoch={args.epochs}")

    cfg = Config(argparse.Namespace(cfg_path=args.cfg_path, options=opts))
    init_distributed_mode(cfg.run_cfg)
    setup_logger()
    cfg.pretty_print()

    task = tasks.setup_task(cfg)
    datasets = task.build_datasets(cfg)
    model = task.build_model(cfg)

    runner_cls = registry.get_runner_class(cfg.run_cfg.get("runner", "runner_base"))
    runner = runner_cls(cfg=cfg, job_id=now(), task=task, model=model, datasets=datasets)

    # 获取训练集
    _ = runner.dataloaders
    train_split = runner.datasets["train"]
    train_ds = train_split[0] if isinstance(train_split, (list, tuple)) else train_split

    # 加载权重
    wpath = args.weights_file
    if not os.path.isabs(wpath):
        cand = os.path.join(WEIGHTS_DIR, os.path.basename(wpath))
        wpath = cand if os.path.isfile(cand) else wpath
    print(f"加载权重: {os.path.abspath(wpath)}")
    weights = torch.load(wpath, map_location="cpu")
    if isinstance(weights, torch.Tensor):
        weights = weights.tolist()

    if len(weights) != len(train_ds):
        raise SystemExit(f"权重数量 {len(weights)} ≠ 训练集 {len(train_ds)}")

    # 构建加权 DataLoader
    first_ds = next(iter(cfg.config.datasets.keys()))
    batch_size = int(cfg.config.datasets[first_ds].batch_size)
    num_workers = int(cfg.run_cfg.num_workers)
    collate_fn = getattr(train_ds, "collater", None)
    use_dist = getattr(cfg.run_cfg, "distributed", False)

    if use_dist:
        from medpe_vqa.common.dist_utils import get_rank, get_world_size
        rank, world_size = get_rank(), get_world_size()
        sampler = DistributedWeightedSampler(weights, len(weights), rank, world_size, cfg.run_cfg.get("seed", 42))
    else:
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    loader = DataLoader(train_ds, batch_size=batch_size, num_workers=num_workers,
                        pin_memory=True, sampler=sampler, shuffle=False,
                        collate_fn=collate_fn, drop_last=True)
    loader = PrefetchLoader(loader)
    runner._dataloaders["train"] = IterLoader(loader, use_distributed=use_dist)
    print(f"使用加权采样 (n_weights={len(weights)}, sampler={'DDP' if use_dist else 'single'})")
    runner.train()


if __name__ == "__main__":
    main()
