#!/bin/bash
# Stage-1 pretraining (2 GPUs). Run from repo root via this script.
set -euo pipefail

export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p medpe_vqa/outputs/stage1_pe_lora
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="medpe_vqa/outputs/stage1_pe_lora/training_${TIMESTAMP}.log"

nohup python -m torch.distributed.run \
    --master_port=29600 \
    --nproc_per_node=2 \
    train.py \
    --cfg-path train_configs/stage1_pretrain.yaml \
    > "$LOG_FILE" 2>&1 &

TRAIN_PID=$!
echo "Training started, PID: $TRAIN_PID"
echo "Log: $REPO_ROOT/$LOG_FILE"
echo "Tail: tail -f $REPO_ROOT/$LOG_FILE"
echo "Stop: kill $TRAIN_PID"
