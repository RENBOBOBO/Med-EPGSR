"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import wandb

import medpe_vqa.tasks as tasks
from medpe_vqa.common.config import Config
from medpe_vqa.common.dist_utils import get_rank, init_distributed_mode
from medpe_vqa.common.logger import setup_logger
from medpe_vqa.common.optims import (
    LinearWarmupCosineLRScheduler,
    LinearWarmupStepLRScheduler,
)
from medpe_vqa.common.registry import registry
from medpe_vqa.common.utils import now

# imports modules for registration
from medpe_vqa.datasets.builders import *
from medpe_vqa.models import *
from medpe_vqa.processors import *
from medpe_vqa.runners import *
from medpe_vqa.tasks import *


def parse_args():
    parser = argparse.ArgumentParser(description="Training")

    parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file (deprecate), "
        "change to --cfg-options instead.",
    )
    args = parser.parse_args()

    return args


def setup_seeds(config):
    seed = config.run_cfg.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True


def get_runner_class(cfg):
    """
    Get runner class from config. Default to epoch-based runner.
    """
    runner_cls = registry.get_runner_class(cfg.run_cfg.get("runner", "runner_base"))

    return runner_cls


def main():
    # allow auto-dl completes on main process without timeout when using NCCL backend.
    # os.environ["NCCL_BLOCKING_WAIT"] = "1"

    # set before init_distributed_mode() to ensure the same job_id shared across all ranks.
    job_id = now()
    args = parse_args()
    cfg = Config(args)

    init_distributed_mode(cfg.run_cfg)
    setup_seeds(cfg)

    # set after init_distributed_mode() to only log on master.
    setup_logger()
    cfg.pretty_print()

    task = tasks.setup_task(cfg)
    datasets = task.build_datasets(cfg)
    model = task.build_model(cfg)

    # if cfg.run_cfg.wandb_log:
    #     wandb.login()
    #     wandb.init(project="minigptv", name=cfg.run_cfg.job_name)
    #     wandb.watch(model)

    # 断点恢复与阶段初始化优先级提示：
    # - 若设置了 run.resume_ckpt_path，则用于“同阶段断点续训”，忽略 model.ckpt 的初始化（避免混淆优化器/epoch状态）。
    # - 若未设置 run.resume_ckpt_path，但设置了 model.ckpt，则用于“从上一阶段初始化模型权重”。
    # 实际加载逻辑在 runner/_load_checkpoint 与 model.from_config 内分别处理，这里只提示使用者。

    runner = get_runner_class(cfg)(
        cfg=cfg, job_id=job_id, task=task, model=model, datasets=datasets
    )
    runner.train()


if __name__ == "__main__":
    main()
