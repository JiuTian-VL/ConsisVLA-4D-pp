"""Export an inference bundle without modifying the original training checkpoint.

Copies model.safetensors byte-for-byte, strips local paths from JSON metadata,
and includes checkpoint normalization statistics. No optimizer or training data.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from openpi.shared.consis_paths import normalization_asset_id
from openpi.shared.consis_paths import read_checkpoint_metadata


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_metadata(metadata):
    """Retain architecture/normalization conventions; omit training-machine details."""
    original = metadata["config"]
    model = dict(original["model"])
    if not model.get("use_consis") or model.get("consis_version") != 2:
        raise ValueError("Only the current Consis v2 checkpoint format is supported")
    if original["name"] != "pi05_libero_consis":
        raise ValueError("This release exporter targets pi05_libero_consis")
    for key in list(model):
        if key.endswith(("_path", "_root", "_checkpoint")) or key == "consis_video_encoder_cfg":
            model.pop(key)
    # Restoring the shipped config uses the packaged CLEVRER YAML, without local paths.
    data = original["data"]
    convention = {key: data[key] for key in ("gripper_one_is_open", "gripper_is_binary") if key in data}
    return {
        "global_step": metadata["global_step"],
        "format": "consis-inference-v1",
        "config": {
            "name": original["name"],
            "model": model,
            "pytorch_training_precision": original.get("pytorch_training_precision", model["dtype"]),
            "data": {
                **convention,
                "repo_id": "libero",
                "repo_ids": [],
                "assets": {"assets_dir": None, "asset_id": data["assets"]["asset_id"]},
                "base_config": {"use_quantile_norm": data.get("base_config", {}).get("use_quantile_norm", False)},
            },
        },
    }


def export(checkpoint, output, *, videosaur=None, dinov2=None, tokenizer=None):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if checkpoint == output or checkpoint in output.parents:
        raise ValueError("Export outside the original checkpoint directory")
    original = read_checkpoint_metadata(checkpoint)
    metadata = release_metadata(original)
    asset_id = metadata["config"]["data"]["assets"]["asset_id"]
    stats = checkpoint / "assets" / normalization_asset_id(checkpoint, asset_id) / "norm_stats.json"
    if not stats.is_file():
        raise FileNotFoundError(stats)
    if not videosaur or not Path(videosaur).is_file():
        raise FileNotFoundError("Supply --videosaur-checkpoint (the same CLEVRER encoder used in training)")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".consis-export-", dir=output.parent))
    try:

        def copy_file(source, relative):
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            source_hash = sha256(source)
            if source_hash != sha256(target):
                raise RuntimeError(f"Copy checksum mismatch for {relative}")
            return source_hash

        weight_hash = copy_file(checkpoint / "model.safetensors", "model.safetensors")
        copy_file(stats, "assets/norm_stats.json")
        copy_file(videosaur, "assets/teachers/videosaur.ckpt")
        if tokenizer:
            copy_file(tokenizer, "assets/tokenizer.model")
        if dinov2:
            source = Path(dinov2)
            if not (source / "config.json").is_file() or not (source / "model.safetensors").is_file():
                raise FileNotFoundError("DINOv2 directory requires config.json and model.safetensors")
            for name in ("config.json", "model.safetensors"):
                copy_file(source / name, Path("assets/dinov2") / name)
        (staging / "assets/metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        root = Path(__file__).resolve().parents[1]
        for name in ("LICENSE", "LICENSE_GEMMA.txt", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            if (root / name).is_file():
                copy_file(root / name, Path("assets") / name)
        if (root / "licenses").is_dir():
            shutil.copytree(root / "licenses", staging / "assets/licenses")
        copy_file(
            root / "src/openpi/models_pytorch/consis/vendor_videosaur/src/videosaur/LICENSE",
            "assets/licenses/VIDEOSAUR-LICENSE",
        )
        manifest = {
            "format": "consis-inference-v1",
            "config": "pi05_libero_consis",
            "global_step": metadata["global_step"],
            "model_sha256": weight_hash,
            "files": {
                str(path.relative_to(staging)): {"size": path.stat().st_size, "sha256": sha256(path)}
                for path in sorted(staging.rglob("*"))
                if path.is_file()
            },
        }
        (staging / "assets/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "model_sha256": weight_hash, "files": len(manifest["files"])}, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--videosaur-checkpoint", type=Path, default=os.environ.get("CONSIS_VIDEOSAUR_CKPT"))
    parser.add_argument("--dinov2-dir", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    export(
        args.checkpoint,
        args.output,
        videosaur=args.videosaur_checkpoint,
        dinov2=args.dinov2_dir,
        tokenizer=args.tokenizer,
    )
