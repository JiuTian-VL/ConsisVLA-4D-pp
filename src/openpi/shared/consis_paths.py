"""Portable resource locations; checkpoint tensor shapes never depend on these paths."""

import json
import os
from pathlib import Path

INFERENCE_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "models_pytorch/consis/vendor_videosaur/src/videosaur/configs/inference/clevrer_dinov2.yml"
)


def video_config_path(value=None):
    """Keep valid custom configs; relocate historical repository-relative defaults."""
    if value and Path(value).is_file():
        return str(Path(value).resolve())
    if value and not str(value).replace("\\", "/").endswith("configs/inference/clevrer_dinov2.yml"):
        raise FileNotFoundError(f"VideoSAUR inference config does not exist: {value}")
    return str(INFERENCE_CONFIG)


def inference_paths(checkpoint_dir, model):
    """Explicit environment > bundled resource > saved resource/default."""
    root = Path(checkpoint_dir)
    updates = {
        "consis_video_encoder_cfg": video_config_path(
            os.environ.get("CONSIS_VIDEO_ENCODER_CFG") or model.consis_video_encoder_cfg
        )
    }
    resources = (
        ("CONSIS_VIDEOSAUR_CKPT", "consis_video_checkpoint", "assets/teachers/videosaur.ckpt"),
        ("CONSIS_DINOV2_PATH", "consis_dinov2_path", "assets/dinov2"),
        ("CONSIS_TOKENIZER_PATH", "tokenizer_path", "assets/tokenizer.model"),
    )
    for variable, field, relative in resources:
        override = os.environ.get(variable)
        bundled = root / relative
        if override:
            updates[field] = str(Path(override).expanduser().resolve())
        elif bundled.exists():
            updates[field] = str(bundled.resolve())
    return updates


def checkpoint_metadata_path(checkpoint_dir):
    """Prefer compact release assets; retain existing checkpoint formats."""
    root = Path(checkpoint_dir)
    for relative in ("assets/metadata.json", "metadata.json", "metadata.pt"):
        candidate = root / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No checkpoint metadata found in {root}")


def read_checkpoint_metadata(checkpoint_dir):
    path = checkpoint_metadata_path(checkpoint_dir)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def normalization_asset_id(checkpoint_dir, saved_asset_id):
    """A flat release assets directory is its own normalization asset."""
    if (Path(checkpoint_dir) / "assets/norm_stats.json").is_file():
        return "."
    return saved_asset_id
