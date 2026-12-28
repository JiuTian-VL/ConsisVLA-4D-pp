#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source scripts-sh/_common.sh
CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints/pi05_libero_consis/consis_v1/20000}"
if [[ -z "${CONSIS_VIDEOSAUR_CKPT:-}" && ! -f "$CKPT_DIR/assets/teachers/videosaur.ckpt" ]]; then
    echo "Set CONSIS_VIDEOSAUR_CKPT or use a release bundle with assets/teachers/videosaur.ckpt." >&2
    exit 1
fi
unset CONSIS_NORM_STATS_DIR

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" uv run --no-sync scripts/serve_policy.py \
    --env LIBERO --port "${PORT:-58585}" \
    policy:checkpoint --policy.config pi05_libero_consis --policy.dir "$CKPT_DIR" "$@"
