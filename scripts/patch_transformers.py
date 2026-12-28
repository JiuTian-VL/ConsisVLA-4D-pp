"""Install OpenPI's required Transformers 4.53.2 replacements in this interpreter."""

import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil


def patch(*, check_only=False):
    if importlib.metadata.version("transformers") != "4.53.2":
        raise RuntimeError("These replacements require transformers==4.53.2")
    spec = importlib.util.find_spec("transformers")
    target = Path(spec.origin).parent
    from openpi import __file__ as package_file

    source = Path(package_file).parent / "models_pytorch/transformers_replace"
    files = sorted(p for p in source.rglob("*.py") if "__pycache__" not in p.parts)
    if not files:
        raise FileNotFoundError(source)
    for path in files:
        destination = target / path.relative_to(source)
        if not check_only:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        if (
            not destination.is_file()
            or hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(destination.read_bytes()).digest()
        ):
            raise RuntimeError(f"Transformers replacement missing or different: {destination}")
    print(f"Verified {len(files)} Transformers replacement files in {target}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    patch(check_only=parser.parse_args().check)
