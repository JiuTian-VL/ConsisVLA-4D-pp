#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export GIT_LFS_SKIP_SMUDGE=1
uv sync --locked
uv run --no-sync python scripts/patch_transformers.py
echo "ConsisVLA-4D++ environment ready. See docs/usage.md for checkpoints and simulators."
