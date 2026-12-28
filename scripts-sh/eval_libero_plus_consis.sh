#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts-sh/_common.sh

export LIBERO_ROOT="${LIBERO_PLUS_ROOT:-$PWD/third_party/LIBERO-plus}"
export PYTHON_BIN="${PYTHON_BIN:-$PWD/examples/libero/.venv/bin/python}"
export LOG_DIR="${LOG_DIR:-eval_logs/libero_plus_consis}"
export VIDEO_DIR="${VIDEO_DIR:-eval_videos/libero_plus_consis}"
export NUM_TRIALS="${NUM_TRIALS:-1}"
export NUM_SHARDS="${NUM_SHARDS:-5}"
export LIBERO_CONFIG_PATH="${LIBERO_PLUS_CONFIG_PATH:-$LOG_DIR/libero_config}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/consis-libero-plus-numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/consis-libero-plus-matplotlib}"

# Use the Plus package and all of its resources, without changing the original
# LIBERO installation or the standard evaluation configuration.
"$PYTHON_BIN" - "$LIBERO_ROOT" "$LIBERO_CONFIG_PATH" <<'PY'
from pathlib import Path
import sys
import yaml

root = Path(sys.argv[1]).resolve()
benchmark = root / "libero" / "libero"
paths = {
    "benchmark_root": str(benchmark),
    "bddl_files": str(benchmark / "bddl_files"),
    "init_states": str(benchmark / "init_files"),
    "datasets": str(root / "libero" / "datasets"),
    "assets": str(benchmark / "assets"),
}
for key in ("bddl_files", "init_states", "assets"):
    if not Path(paths[key]).is_dir():
        raise FileNotFoundError("Missing LIBERO-Plus resource: " + paths[key])
config_dir = Path(sys.argv[2])
config_dir.mkdir(parents=True, exist_ok=True)
(config_dir / "config.yaml").write_text(yaml.safe_dump(paths))
PY

exec bash scripts-sh/eval_libero_consis.sh "$@"
