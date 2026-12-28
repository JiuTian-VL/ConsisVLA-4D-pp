#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts-sh/_common.sh

export SETTINGS=randomized
export PORT="${PORT:-58686}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints/pi05_robotwin_consis/consis_robotwin_v1/10000}"
# Separate output/lock/summary files allow clean and randomized to run together.
export OUTPUT_DIR="${OUTPUT_DIR:-$PWD/eval_logs/robotwin_consis_$(basename "$CKPT_DIR")_randomized}"

exec bash scripts-sh/eval_robotwin_consis.sh "$@"
