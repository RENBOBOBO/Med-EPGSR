#!/bin/bash
# Stage-2 pretraining: ./start_stage2.sh {start|stop|status|logs}
set -euo pipefail

export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="medpe_vqa/outputs/stage2_pe_lora"
PID_FILE="$OUT_DIR/training.pid"
LOG_PATH_FILE="$OUT_DIR/current_training.log"

mkdir -p "$OUT_DIR"

start_training() {
    echo "Starting stage-2 training..."
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "Stage-2 already running (PID: $PID)"
            return 1
        fi
        rm -f "$PID_FILE"
    fi

    RESUME_CHECKPOINT=$(grep "resume_ckpt_path:" train_configs/stage2_pretrain.yaml | head -1 | cut -d'"' -f2)
    if [ -n "$RESUME_CHECKPOINT" ] && [ -f "$RESUME_CHECKPOINT" ]; then
        echo "Resume checkpoint found: $RESUME_CHECKPOINT"
    else
        echo "No resume checkpoint file on disk (path in yaml missing or file not found); training may start from scratch."
    fi

    LOG_FILE="$OUT_DIR/training_$(date +"%Y%m%d_%H%M%S").log"
    echo "$REPO_ROOT/$LOG_FILE" > "$LOG_PATH_FILE"

    nohup python -m torch.distributed.run \
        --master_port=29601 \
        --nproc_per_node=2 \
        train.py \
        --cfg-path train_configs/stage2_pretrain.yaml \
        > "$LOG_FILE" 2>&1 &

    TRAIN_PID=$!
    echo "$TRAIN_PID" > "$PID_FILE"
    echo "Started, PID: $TRAIN_PID"
    echo "Log: $REPO_ROOT/$LOG_FILE"
    echo "Tail: tail -f $(cat "$LOG_PATH_FILE")"
    echo "Stop: $0 stop"
}

stop_training() {
    echo "Stopping stage-2..."
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            kill "$PID"
            echo "Sent SIGTERM to $PID"
        else
            echo "PID $PID not running"
        fi
        rm -f "$PID_FILE"
    else
        echo "No PID file"
    fi
}

check_status() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "Stage-2 running (PID: $PID)"
            ps -p "$PID" -o pid,ppid,cmd,etime,pcpu,pmem
        else
            echo "Stale PID file"
            rm -f "$PID_FILE"
        fi
    else
        echo "Stage-2 not running"
    fi
}

show_logs() {
    if [ ! -f "$LOG_PATH_FILE" ]; then
        echo "No log path recorded; start training first."
        return 1
    fi
    L=$(cat "$LOG_PATH_FILE")
    if [ ! -f "$L" ]; then
        echo "Log file missing: $L"
        return 1
    fi
    echo "Tailing: $L (Ctrl+C to exit)"
    tail -f "$L"
}

case "${1:-}" in
    start) start_training ;;
    stop) stop_training ;;
    status) check_status ;;
    logs) show_logs ;;
    *)
        echo "Usage: $0 {start|stop|status|logs}"
        exit 1
        ;;
esac
