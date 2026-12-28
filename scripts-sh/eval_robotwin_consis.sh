#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts-sh/_common.sh

export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$PWD/third_party/RoboTwin}"
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-$PWD/examples/robotwin/.venv/bin/python}"
CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints/pi05_robotwin_consis/consis_robotwin_v1/10000}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/eval_logs/robotwin_consis_$(basename "$CKPT_DIR")}"
SETTINGS="${SETTINGS:-clean randomized}"
EVAL_EPISODES="${EVAL_EPISODES:-100}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONPATH="$PWD/examples/robotwin:$PWD/packages/openpi-client/src:$ROBOTWIN_ROOT:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/consis-robotwin-matplotlib}"
export NO_PROXY="${NO_PROXY:-},localhost,127.0.0.1,${HOST:-127.0.0.1}"
export no_proxy="$NO_PROXY"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# The base Conda ffmpeg lacks libx264; RoboTwin's native video writer needs it.
export PATH="${FFMPEG_DIR:-/usr/bin}:$PATH"

if [[ ! -x "$ROBOTWIN_PYTHON" || ! -f "$CKPT_DIR/model.safetensors" ]]; then
    echo "Check ROBOTWIN_PYTHON and CKPT_DIR." >&2
    exit 1
fi
if ! [[ "$EVAL_EPISODES" =~ ^[1-9][0-9]*$ ]]; then
    echo "EVAL_EPISODES must be positive." >&2
    exit 1
fi
if [[ -n "${TASKS:-}" ]]; then
    read -r -a tasks <<< "$TASKS"
else
    mapfile -t tasks < <("$ROBOTWIN_PYTHON" - "$ROBOTWIN_ROOT" <<'PY'
from pathlib import Path
import sys
for task in sorted((Path(sys.argv[1]) / "envs").glob("*.py")):
    if not task.stem.startswith("_"):
        print(task.stem)
PY
    )
fi

if [[ ${#tasks[@]} -eq 0 ]]; then echo "No tasks selected." >&2; exit 1; fi
setting_count=0
for setting in $SETTINGS; do
    if [[ "$setting" != clean && "$setting" != randomized ]]; then
        echo "SETTINGS must contain clean and/or randomized." >&2
        exit 1
    fi
    setting_count=$((setting_count + 1))
done
echo "RoboTwin: ${#tasks[@]} tasks x $EVAL_EPISODES episodes x $setting_count settings = $((${#tasks[@]} * EVAL_EPISODES * setting_count)) episodes; checkpoint=$CKPT_DIR"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "Settings: $SETTINGS"
    echo "Tasks: ${tasks[*]}"
    echo "Output: $OUTPUT_DIR"
    exit 0
fi
mkdir -p "$OUTPUT_DIR"
exec 9> "$OUTPUT_DIR/.eval.lock"
if ! flock -n 9; then
    echo "Another evaluation is already using $OUTPUT_DIR" >&2
    exit 1
fi
for setting in $SETTINGS; do
    for task in "${tasks[@]}"; do
        output="$OUTPUT_DIR/$setting/$task"
        mkdir -p "$output"
        echo "Evaluating $setting/$task; log=$output/eval.log"
        command=("$ROBOTWIN_PYTHON" examples/robotwin/main.py
            --robotwin-root "$ROBOTWIN_ROOT" --task "$task" --setting "$setting"
            --episodes "$EVAL_EPISODES" --seed "${SEED:-0}"
            --host "${HOST:-127.0.0.1}" --port "${PORT:-58686}"
            --checkpoint-dir "$CKPT_DIR" --replan-steps "${REPLAN_STEPS:-50}"
            --instruction-type "${INSTRUCTION_TYPE:-unseen}" --output-dir "$output" "$@")
        setsid "${command[@]}" >> "$output/eval.log" 2>&1 &
        child=$!
        trap 'kill -- "-$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 130' INT TERM
        if wait "$child"; then
            "$ROBOTWIN_PYTHON" examples/robotwin/summarize.py "$OUTPUT_DIR"
        else
            status=$?
            "$ROBOTWIN_PYTHON" examples/robotwin/summarize.py "$OUTPUT_DIR"
            echo "Evaluation failed ($status); inspect $output/eval.log" >&2
            exit "$status"
        fi
        trap - INT TERM
    done
done
echo "Results: $OUTPUT_DIR/summary.csv"
