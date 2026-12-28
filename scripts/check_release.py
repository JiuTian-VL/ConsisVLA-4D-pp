"""Check maintained release docs/resources and optionally make a clean source archive.

This inspects the current source tree, not Git history or third-party permissions.
Run --bundle separately to verify every exported model file against its manifest.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
from urllib.parse import unquote
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {
    ".git",
    ".agents",
    ".codex",
    ".aws",
    ".venv",
    "assets",
    "checkpoints",
    "data",
    "dist",
    "releases",
    "wandb",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "demo_outputs",
}
GENERATED_SUFFIXES = {".pyc", ".safetensors", ".ckpt", ".pt", ".pth", ".mp4", ".npy", ".npz", ".log", ".pdf"}


def source_files():
    if (ROOT / ".git").exists():
        names = (
            subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
            .decode()
            .split("\0")
        )
    else:
        names = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())["files"]
    for name in sorted(set(names) - {""}):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid source manifest member: {name}")
        root_outputs = {"assets", "checkpoints", "data", "dist", "releases", "wandb", "demo_outputs"}
        cache_directories = EXCLUDED - root_outputs
        if (
            path.parts[0] in root_outputs
            or any(part in cache_directories for part in path.parts)
            or any(part.startswith("eval_") for part in path.parts[:-1])
        ):
            continue
        if path.name.startswith(".env") and path.name != ".env.example":
            continue
        if path.suffix in GENERATED_SUFFIXES or name == "examples/libero/config/config.yaml":
            continue
        absolute = ROOT / path
        if absolute.is_symlink():
            raise ValueError(f"Review source symlink before export: {path}")
        if absolute.is_file():
            yield path


def check_docs():
    documents = [ROOT / "README.md", ROOT / "THIRD_PARTY_NOTICES.md"]
    documents.extend(sorted((ROOT / "docs").glob("*.md")))
    checked = 0
    for document in documents:
        content = re.sub(r"```.*?```", "", document.read_text(), flags=re.DOTALL)
        for raw_target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", content):
            target = raw_target.strip().strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or target.startswith("#"):
                continue
            path = (document.parent / unquote(parsed.path)).resolve()
            if not path.exists():
                raise ValueError(f"Broken local documentation link in {document.relative_to(ROOT)}: {target}")
            checked += 1
    return {"documents": len(documents), "local_links": checked}


def check_sources(files):
    published = {str(path) for path in files}
    # Maintained public entrypoints must not depend on a contributor's mount points.
    private_path = re.compile(r"/(?:data\d+|Users|home)/[A-Za-z0-9_]")
    for path in files:
        maintained = (
            path.parts[0] in {"scripts", "scripts-sh", "docs"}
            or str(path).startswith(("examples/libero/", "examples/robotwin/", "src/openpi/"))
            or path.name in {"README.md", ".env.example"}
        )
        if not maintained or "vendor_" in str(path) or "transformers_replace" in path.parts:
            continue
        if path.suffix not in {".py", ".sh", ".md", ".yaml", ".yml"} and path.name != ".env.example":
            continue
        if private_path.search((ROOT / path).read_text()):
            raise ValueError(f"Machine-specific path in maintained source: {path}")
    for resource in (
        "src/openpi/models_pytorch/consis/vendor_videosaur/src/videosaur/configs/inference/clevrer_dinov2.yml",
        "src/openpi/models_pytorch/consis/vendor_videosaur/src/videosaur/LICENSE",
        "src/openpi/models_pytorch/consis/vendor_videosaur/src/videosaur/videosaur/data/__init__.py",
        "src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py",
        "LICENSE",
        "LICENSE_GEMMA.txt",
        "NOTICE",
        "licenses/VGGT-LICENSE.txt",
        "licenses/DINOV2-LICENSE",
    ):
        if not (ROOT / resource).is_file():
            raise FileNotFoundError(resource)
        if resource not in published:
            raise ValueError(f"Required source resource excluded from archive: {resource}")


def verify_bundle(directory):
    directory = directory.resolve()
    manifest_path = directory / "assets/manifest.json"
    if not manifest_path.is_file():
        manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    total = 0
    for name, expected in manifest["files"].items():
        path = (directory / name).resolve()
        if directory not in path.parents or not path.is_file():
            raise ValueError(f"Invalid bundle member: {name}")
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"Bundle size differs: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Bundle checksum differs: {name}")
        total += path.stat().st_size
    return {"files": len(manifest["files"]), "bytes": total, "model_sha256": manifest["model_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--source-archive", type=Path)
    args = parser.parse_args()
    files = list(source_files())
    check_sources(files)
    report = {"source_files": len(files), "docs": check_docs()}
    if args.bundle:
        report["bundle"] = verify_bundle(args.bundle)
    if args.source_archive:
        if args.source_archive.exists():
            raise FileExistsError(args.source_archive)
        args.source_archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.source_archive, "w:gz") as archive:
            for path in files:
                archive.add(ROOT / path, arcname=Path("consisvla-4dpp") / path, recursive=False)
            contents = (json.dumps({"files": [str(path) for path in files]}, indent=2) + "\n").encode()
            manifest = tarfile.TarInfo("consisvla-4dpp/SOURCE_MANIFEST.json")
            manifest.size = len(contents)
            archive.addfile(manifest, io.BytesIO(contents))
        report["source_archive"] = str(args.source_archive)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
