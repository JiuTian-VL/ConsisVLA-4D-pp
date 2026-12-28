"""Generate a LIBERO simulator configuration for an arbitrary checkout (Python 3.8+)."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.libero_root.resolve()
    benchmark = root / "libero/libero"
    paths = {
        "benchmark_root": str(benchmark),
        "bddl_files": str(benchmark / "bddl_files"),
        "init_states": str(benchmark / "init_files"),
        "datasets": str(root / "libero/datasets"),
        "assets": str(benchmark / "assets"),
    }
    for key in ("bddl_files", "init_states", "assets"):
        if not Path(paths[key]).is_dir():
            raise FileNotFoundError("Missing LIBERO resource: " + paths[key])
    args.config_dir.mkdir(parents=True, exist_ok=True)
    (args.config_dir / "config.yaml").write_text(yaml.safe_dump(paths))


if __name__ == "__main__":
    main()
