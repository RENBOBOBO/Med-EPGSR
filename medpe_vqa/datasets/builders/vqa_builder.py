"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import logging
import warnings

from medpe_vqa.common.registry import registry
from medpe_vqa.datasets.builders.base_dataset_builder import BaseDatasetBuilder
from medpe_vqa.datasets.datasets.slake_vqa import SLAKEVQADataset, SLAKEVQAEvalDataset
from medpe_vqa.datasets.datasets.dmevqa_dataset import DMEVQADataset,DMEVQAEvalDataset
from medpe_vqa.datasets.datasets.vqa_rad_dataset import VQARADEvalDataset,VQARADDataset
from medpe_vqa.datasets.datasets.pathvqa_dataset import PathVQADataset, PathVQAEvalDataset
from medpe_vqa.datasets.datasets.vqa_med_2019_dataset import VQAMed2019Dataset, VQAMed2019EvalDataset


@registry.register_builder("slake")
class SLAKEVQABuilder(BaseDatasetBuilder):
    train_dataset_cls = SLAKEVQADataset
    eval_dataset_cls = SLAKEVQAEvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/slake/slake_vqa.yaml",
    }

@registry.register_builder("dme_vqa")
class DMEVQABuilder(BaseDatasetBuilder):
    train_dataset_cls = DMEVQADataset
    eval_dataset_cls = DMEVQAEvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/dme_vqa/dme_vqa.yaml",
    }

@registry.register_builder("vqa_rad")
class VQARADBuilder(BaseDatasetBuilder):
    train_dataset_cls = VQARADDataset
    eval_dataset_cls = VQARADEvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/vqa_rad/vqa_rad.yaml",
    }

@registry.register_builder("pathvqa")
class PathVQABuilder(BaseDatasetBuilder):
    train_dataset_cls = PathVQADataset
    eval_dataset_cls = PathVQAEvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/pathvqa/pathvqa.yaml",
    }

@registry.register_builder("vqa_med_2019")
class VQAMed2019Builder(BaseDatasetBuilder):
    train_dataset_cls = VQAMed2019Dataset
    eval_dataset_cls = VQAMed2019EvalDataset

    DATASET_CONFIG_DICT = {
        "default": "configs/datasets/vqa_med_2019/vqa_med_2019.yaml",
    }
