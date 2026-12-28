#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts-sh/_common.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export LIBERO_ROOT="${LIBERO_ROOT:-$PWD/third_party/libero}"
export PYTHONPATH="$LIBERO_ROOT:$PWD/packages/openpi-client/src:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$PWD/examples/libero/config}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1

# Default: launch 8 simulation workers. SHARD_ID selects one zero-based worker.
# PORTS can list one inference port per shard; a single PORT is shared otherwise.
PYTHON_BIN="${PYTHON_BIN:-$PWD/examples/libero/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-eval_logs/consis_slot_fusion_delta_sla}"
VIDEO_DIR="${VIDEO_DIR:-eval_videos/consis_slot_fusion_delta_sla}"
NUM_SHARDS="${NUM_SHARDS:-8}"
SHARD_ID="${SHARD_ID:-all}"
NUM_TRIALS="${NUM_TRIALS:-50}"
SEED="${SEED:-7}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
RESUME="${RESUME:-0}"
DRY_RUN="${DRY_RUN:-0}"

if ! [[ "$RESUME" =~ ^[01]$ && "$DRY_RUN" =~ ^[01]$ ]]; then
    echo "RESUME and DRY_RUN must be 0 or 1." >&2
    exit 1
fi
if [[ "$DRY_RUN" == 1 && "$RESUME" != 1 ]]; then
    echo "DRY_RUN requires RESUME=1." >&2
    exit 1
fi

if ! [[ "$NUM_SHARDS" =~ ^[1-9][0-9]*$ && "$NUM_TRIALS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_SHARDS and NUM_TRIALS must be positive integers." >&2
    exit 1
fi
if [[ "$SHARD_ID" != all ]] && ! [[ "$SHARD_ID" =~ ^(0|[1-9][0-9]*)$ && "$SHARD_ID" -lt "$NUM_SHARDS" ]]; then
    echo "SHARD_ID must be all or an integer in [0, NUM_SHARDS)." >&2
    exit 1
fi
read -r -a ports <<< "${PORTS:-${PORT:-58585}}"
# Accept both comma-separated and space-separated port lists.
if [[ "${#ports[@]}" -eq 1 && "${ports[0]}" == *,* ]]; then
    IFS=, read -r -a ports <<< "${ports[0]}"
fi
if [[ "${#ports[@]}" -ne 1 && "${#ports[@]}" -ne "$NUM_SHARDS" ]]; then
    echo "PORTS must contain one port or NUM_SHARDS ports." >&2
    exit 1
fi
# Keep shard ownership and output paths controlled by this script.
for arg in "$@"; do
    case "$arg" in
        --args.num-shards*|--args.shard-id*|--args.results-path*|--args.video-out-path*|--args.num-trials-per-task*|--args.task-suite-name*|--args.port*|--args.seed*|--args.resume*|--args.no-resume*)
            echo "Set NUM_SHARDS, SHARD_ID, NUM_TRIALS, SUITES, PORT(S), SEED or VIDEO_DIR via environment variables." >&2
            exit 1 ;;
    esac
done

pids=()
cleanup() {
    if [[ "${#pids[@]}" -gt 0 ]]; then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for SUITE in $SUITES; do
    mkdir -p "$LOG_DIR/$SUITE"
    # LIBERO config paths are absolute and generated for this checkout.
    "$PYTHON_BIN" scripts/configure_libero.py --libero-root "$LIBERO_ROOT" --config-dir "$LIBERO_CONFIG_PATH"
    result_paths=()
    for ((shard=0; shard<NUM_SHARDS; shard++)); do
        [[ "$SHARD_ID" == all || "$SHARD_ID" -eq "$shard" ]] || continue
        result_paths+=("$LOG_DIR/$SUITE/shard_${shard}_of_${NUM_SHARDS}.json")
    done
    if [[ "$RESUME" == 1 ]]; then
        "$PYTHON_BIN" examples/libero/evaluation_shards.py --plan-resume \
            --suite "$SUITE" --seed "$SEED" --num-trials "$NUM_TRIALS" --num-shards "$NUM_SHARDS" \
            "${result_paths[@]}"
        if [[ "$DRY_RUN" == 1 ]]; then continue; fi
        backup_dir="$LOG_DIR/$SUITE/resume_backups/$(date +%Y%m%d_%H%M%S)_$$"
        mkdir -p "$backup_dir"
        cp "${result_paths[@]}" "$backup_dir/"
        echo "Saved original results to $backup_dir"
    fi
    pids=()
    for ((shard=0; shard<NUM_SHARDS; shard++)); do
        [[ "$SHARD_ID" == all || "$SHARD_ID" -eq "$shard" ]] || continue
        port="${ports[0]}"
        if [[ "${#ports[@]}" -gt 1 ]]; then
            port="${ports[$shard]}"
        fi
        tag="shard_${shard}_of_${NUM_SHARDS}"
        log_path="$LOG_DIR/$SUITE/$tag.log"
        result_path="$LOG_DIR/$SUITE/$tag.json"
        command=("$PYTHON_BIN" examples/libero/main.py
            --args.host "${HOST:-127.0.0.1}" --args.port "$port"
            --args.task-suite-name "$SUITE" --args.num-trials-per-task "$NUM_TRIALS"
            --args.num-shards "$NUM_SHARDS" --args.shard-id "$shard"
            --args.results-path "$result_path"
            --args.replan-steps 5 --args.require-consis-model
            --args.resize-size 224 --args.seed "$SEED"
            --args.video-out-path "$VIDEO_DIR/$SUITE/$tag" "$@")
        if [[ "$RESUME" == 1 ]]; then command+=(--args.resume); fi
        echo "$SUITE $tag -> ${HOST:-127.0.0.1}:$port; log: $log_path"
        if [[ "$SHARD_ID" == all ]]; then
            if [[ "$RESUME" == 1 ]]; then
                "${command[@]}" >> "$log_path" 2>&1 &
            else
                "${command[@]}" > "$log_path" 2>&1 &
            fi
            pids+=("$!")
        else
            if [[ "$RESUME" == 1 ]]; then
                "${command[@]}" 2>&1 | tee -a "$log_path"
            else
                "${command[@]}" 2>&1 | tee "$log_path"
            fi
        fi
    done
    failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then failed=1; fi
    done
    pids=()
    if [[ "$failed" -ne 0 ]]; then
        echo "An evaluation worker failed; inspect $LOG_DIR/$SUITE/shard_*.log" >&2
        exit 1
    fi
    if [[ "$SHARD_ID" == all || "$NUM_SHARDS" -eq 1 ]]; then
        "$PYTHON_BIN" examples/libero/evaluation_shards.py \
            --output "$LOG_DIR/$SUITE/summary.json" "${result_paths[@]}"
    fi
done
