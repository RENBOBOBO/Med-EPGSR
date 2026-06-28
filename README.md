# Med-EPGSR: Error-Pattern-Guided Sample Reweighting for Medical VQA

Official implementation of the paper "Med-EPGSR: A Lightweight Error-Pattern-Guided Sample Reweighting Framework for Medical Visual Question Answering".

## Overview

Med-EPGSR is a post-training optimization framework. It identifies validation failures, induces error patterns via LLM reasoning, and performs Error-Pattern-Guided Sample Reweighting (EPGSR) with LoRA-based weighted incremental training.

Base model: **PE-QFormer-Vicuna** (Perception Encoder + Q-Former + Vicuna-7B).

## Environment

```bash
conda env create -f environment.yml
conda activate pe_env
```

## Data & Models

Download datasets (ROCO, PMC-VQA, SLAKE, VQA-RAD, VQA-Med 2019) and pretrained models (PE-Lang-G14-448-Tiling, BLIP-2 Q-Former, Vicuna-7B). Set paths in YAML configs.

## Three-Stage Training

```bash
# Stage 1: ROCO image-text pretraining
python -m torch.distributed.run --master_port=29600 --nproc_per_node=2 \
  train.py --cfg-path train_configs/stage1_pretrain.yaml

# Stage 2: PMC-VQA medical adaptation
# (set model.ckpt to Stage1 checkpoint_best)
python -m torch.distributed.run --master_port=29601 --nproc_per_node=2 \
  train.py --cfg-path train_configs/stage2_pretrain.yaml

# Stage 3: Downstream fine-tuning
# (set model.ckpt to Stage2 checkpoint_best)
python -m torch.distributed.run --master_port=29602 --nproc_per_node=2 \
  train.py --cfg-path train_configs/rad.yaml
```

## Post-Training Optimization (EPGSR)

```bash
export QWEN_API_KEY="your-dashscope-api-key"

# Compute weights from validation results
python agent/compute_weights.py --task rad \
  --val_result_file <output>/result/val_vqa_result.json \
  --val_anno <dataset>/validation.json \
  --save_weights epgsr_weights_rad.pt

# Weighted incremental training
python -m torch.distributed.run --nproc_per_node=2 \
  agent/train_weighted.py --cfg-path train_configs/rad.yaml \
  --weights-file epgsr_weights_rad.pt --epochs 2
```

## Ablation Experiments

### Core Module Ablation
- **Baseline**: Standard visual encoder + Vicuna (no PE, no Q-Former)
- **+ PE-QFormer-Vicuna**: Add Perception Encoder + Q-Former
- **+ Med-EPGSR**: Apply error-pattern-guided reweighting

### Post-Training Optimization Comparison
- **Continue FT**: Same additional epochs, standard fine-tuning
- **Random Reweighting**: Random sample weights (same distribution)
- **Med-EPGSR**: Error-pattern-guided reweighting

See `train_configs/ablation/` for experiment configs.

## Agent Module

| Script | Purpose |
|--------|---------|
| `agent/epgsr.py` | Core EPGSR algorithm |
| `agent/compute_weights.py` | Weight computation CLI |
| `agent/train_weighted.py` | Weighted incremental training |
| `agent/data.py` | Data loading & badcase detection |
| `agent/translate.py` | SLAKE bilingual translation |
| `agent/analyze.py` | Weight distribution analysis |

## Citation

```bibtex
@inproceedings{med-epgsr,
  title     = {Med-EPGSR: A Lightweight Error-Pattern-Guided Sample Reweighting Framework for Medical Visual Question Answering},
  author    = {Anonymous Authors},
  booktitle = {Under Review},
  year      = {2026}
}
```

## Third-Party Code

- `medpe_vqa/external/vision_encoder/`: Meta perception_models (Apache-2.0)
- Other files may retain upstream SPDX headers from LAVIS-style codebase
