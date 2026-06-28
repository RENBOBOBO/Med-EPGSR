#!/bin/bash
# Downstream finetuning: ./start_stage3.sh {rad|slake|vqa_med_2019} {start|stop|status|logs}
# Training writes under medpe_vqa/<output_dir>/ (library_root); PID and launcher logs use the same prefix.
set -euo pipefail

export OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

declare -A TASK_CONFIGS
TASK_CONFIGS["rad"]="train_configs/rad.yaml:outputs/vqa_rad_pe_lora:29602"
TASK_CONFIGS["slake"]="train_configs/slake.yaml:outputs/vqa_slake_pe_lora:29603"
TASK_CONFIGS["vqa_med_2019"]="train_configs/vqa_med_2019.yaml:outputs/vqa_med_2019_pe_lora:29605"

get_task_config() {
    local task=$1
    local config=${TASK_CONFIGS[$task]}
    if [ -z "$config" ]; then
        echo "Unknown task: $task"
        echo "Valid: ${!TASK_CONFIGS[*]}"
        exit 1
    fi
    IFS=':' read -r config_file output_dir port <<< "$config"
    echo "$config_file:$output_dir:$port"
}

start_training() {
    local task=$1
    local config_info
    config_info=$(get_task_config "$task")
    IFS=':' read -r config_file output_dir port <<< "$config_info"

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    # Checkpoints live under medpe_vqa/ (library_root); keep PID/logs alongside that tree.
    OUTPUT_DIR_ABS="$REPO_ROOT/medpe_vqa/$output_dir"
    PID_FILE="$OUTPUT_DIR_ABS/training.pid"
    LOG_PATH_FILE="$OUTPUT_DIR_ABS/current_training.log"
    LOG_FILE="$OUTPUT_DIR_ABS/training_$(date +"%Y%m%d_%H%M%S").log"
    CONFIG_FILE_ABS="$REPO_ROOT/$config_file"

    mkdir -p "$OUTPUT_DIR_ABS"

    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "$task training already running (PID: $PID)"
            return 1
        fi
        rm -f "$PID_FILE"
    fi

    echo "Config: $CONFIG_FILE_ABS"
    cd "$REPO_ROOT" || exit 1
    echo "$LOG_FILE" > "$LOG_PATH_FILE"

    nohup python -m torch.distributed.run \
        --master_port="$port" \
        --nproc_per_node=2 \
        train.py \
        --cfg-path "$config_file" \
        > "$LOG_FILE" 2>&1 &

    TRAIN_PID=$!
    echo "$TRAIN_PID" > "$PID_FILE"
    echo "$task started, PID: $TRAIN_PID"
    echo "Log: $LOG_FILE"
    echo "Tail: tail -f $(cat "$LOG_PATH_FILE")"
}

stop_training() {
    local task=$1
    local config_info
    config_info=$(get_task_config "$task")
    IFS=':' read -r config_file output_dir port <<< "$config_info"

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    OUTPUT_DIR_ABS="$REPO_ROOT/medpe_vqa/$output_dir"
    PID_FILE="$OUTPUT_DIR_ABS/training.pid"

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
        echo "No PID file for $task"
    fi
}

check_status() {
    local task=$1
    local config_info
    config_info=$(get_task_config "$task")
    IFS=':' read -r config_file output_dir port <<< "$config_info"

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    OUTPUT_DIR_ABS="$REPO_ROOT/medpe_vqa/$output_dir"
    PID_FILE="$OUTPUT_DIR_ABS/training.pid"

    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "$task running (PID: $PID)"
            ps -p "$PID" -o pid,ppid,cmd,etime,pcpu,pmem
        else
            echo "Stale PID file for $task"
            rm -f "$PID_FILE"
        fi
    else
        echo "$task not running"
    fi
}

show_logs() {
    local task=$1
    local config_info
    config_info=$(get_task_config "$task")
    IFS=':' read -r config_file output_dir port <<< "$config_info"

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    OUTPUT_DIR_ABS="$REPO_ROOT/medpe_vqa/$output_dir"
    PID_FILE="$OUTPUT_DIR_ABS/training.pid"
    LOG_PATH_FILE="$OUTPUT_DIR_ABS/current_training.log"

    if [ ! -f "$PID_FILE" ]; then
        echo "$task not running"
        return 1
    fi
    PID=$(cat "$PID_FILE")
    if ! ps -p "$PID" > /dev/null 2>&1; then
        echo "$task process not found"
        return 1
    fi
    if [ ! -f "$LOG_PATH_FILE" ]; then
        echo "No log path file; use latest log in $OUTPUT_DIR_ABS"
        L=$(ls -t "$OUTPUT_DIR_ABS"/training_*.log 2>/dev/null | head -1 || true)
        if [ -z "$L" ]; then
            echo "No log files found"
            return 1
        fi
    else
        L=$(cat "$LOG_PATH_FILE")
    fi
    echo "Tailing: $L"
    tail -f "$L"
}

if [ $# -lt 2 ]; then
    echo "Usage: $0 {rad|slake|vqa_med_2019} {start|stop|status|logs}"
    exit 1
fi

TASK=$1
ACTION=$2

case "$ACTION" in
    start) start_training "$TASK" ;;
    stop) stop_training "$TASK" ;;
    status) check_status "$TASK" ;;
    logs) show_logs "$TASK" ;;
    *)
        echo "Unknown action: $ACTION"
        exit 1
        ;;
esac
