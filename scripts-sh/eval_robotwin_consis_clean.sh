#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts-sh/_common.sh

export SETTINGS=clean
export PORT="${PORT:-58685}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints/pi05_robotwin_consis/consis_robotwin_v1/10000}"
# Reuse the original directory so existing clean episodes can resume.
export OUTPUT_DIR="${OUTPUT_DIR:-$PWD/eval_logs/robotwin_consis_$(basename "$CKPT_DIR")}"

exec bash scripts-sh/eval_robotwin_consis.sh "$@"
