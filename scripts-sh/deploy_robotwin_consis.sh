#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source scripts-sh/_common.sh
unset CONSIS_NORM_STATS_DIR

CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints/pi05_robotwin_consis/consis_robotwin_v1/10000}"
for name in model.safetensors metadata.pt; do
    if [[ ! -f "$CKPT_DIR/$name" ]]; then
        echo "Missing checkpoint file: $CKPT_DIR/$name" >&2
        exit 1
    fi
done

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" uv run --no-sync scripts/serve_policy.py \
    --env ROBOTWIN --port "${PORT:-50063}" \
    policy:checkpoint --policy.config pi05_robotwin_consis --policy.dir "$CKPT_DIR" "$@"
