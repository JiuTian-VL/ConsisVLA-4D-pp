"""Release export and relocation must preserve policy weights and conventions."""

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.policies.policy_config import restore_consis_checkpoint_config
from openpi.shared.consis_paths import inference_paths
from openpi.shared.consis_paths import video_config_path
from openpi.training.config import get_config
from scripts.export_consis_checkpoint import export
from scripts.export_consis_checkpoint import sha256


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "original"
    stats = source / "assets/libero_images_consis/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text('{"norm_stats": {}}')
    (source / "model.safetensors").write_bytes(b"unchanged-policy-tensors")
    (source / "optimizer.pt").write_bytes(b"private-optimizer")
    model = dataclasses.asdict(get_config("pi05_libero_consis").model)
    model.update(consis_vggt_weight_path="/private/user/vggt.pt", consis_depth_root="/private/user/depth")
    torch.save(
        {
            "global_step": 20000,
            "config": {
                "name": "pi05_libero_consis",
                "model": model,
                "pytorch_training_precision": "bfloat16",
                "data": {
                    "repo_id": "/private/user/dataset",
                    "repo_ids": [],
                    "assets": {"asset_id": "libero_images_consis"},
                    "gripper_one_is_open": True,
                    "gripper_is_binary": False,
                    "base_config": {"use_quantile_norm": False},
                },
            },
        },
        source / "metadata.pt",
    )
    video = tmp_path / "videosaur.ckpt"
    video.write_bytes(b"same-video-checkpoint")
    return source, video


def test_export_preserves_bytes_strips_paths_and_loads_json_after_relocation(checkpoint, tmp_path, monkeypatch):
    source, video = checkpoint
    original = {p.name: sha256(p) for p in source.iterdir() if p.is_file()}
    output = tmp_path / "bundle"
    manifest = export(source, output, videosaur=video)
    assert sha256(output / "model.safetensors") == original["model.safetensors"]
    assert {path.name for path in output.iterdir()} == {"model.safetensors", "assets"}
    assert (output / "assets/norm_stats.json").read_bytes() == (
        source / "assets/libero_images_consis/norm_stats.json"
    ).read_bytes()
    assert not (output / "metadata.pt").exists()
    assert not (output / "optimizer.pt").exists()
    assert "/private/user" not in (output / "assets/metadata.json").read_text()
    for relative, expected in manifest["files"].items():
        assert sha256(output / relative) == expected["sha256"]
    for name, digest in original.items():
        assert sha256(source / name) == digest
    moved = tmp_path / "moved"
    output.rename(moved)
    monkeypatch.chdir(tmp_path)
    config = restore_consis_checkpoint_config(get_config("pi05_libero_consis"), moved)
    assert config.model.consis_video_history_frames == 10
    assert config.model.consis_num_views == 2
    assert config.model.action_horizon == 10
    assert config.data.gripper_one_is_open
    assert not config.data.gripper_is_binary
    paths = inference_paths(moved, config.model)
    assert paths["consis_video_checkpoint"] == str(moved / "assets/teachers/videosaur.ckpt")
    assert Path(paths["consis_video_encoder_cfg"]).is_file()


def test_export_refuses_overwrite_and_cleans_failed_partial_copy(checkpoint, tmp_path):
    source, video = checkpoint
    output = tmp_path / "bundle"
    output.mkdir()
    with pytest.raises(FileExistsError):
        export(source, output, videosaur=video)
    with pytest.raises(FileNotFoundError):
        export(source, tmp_path / "failed", videosaur=video, tokenizer=tmp_path / "missing.model")
    assert not (tmp_path / "failed").exists()
    assert list(tmp_path.glob(".consis-export-*")) == []


def test_resource_overrides_are_explicit_and_custom_missing_config_is_not_silently_replaced(tmp_path, monkeypatch):
    model = Pi0Config(
        pi05=True,
        use_consis=True,
        pytorch_compile_mode=None,
        consis_video_encoder_cfg="old/checkout/configs/inference/clevrer_dinov2.yml",
    )
    assert Path(video_config_path(model.consis_video_encoder_cfg)).is_file()
    for variable in (
        "CONSIS_VIDEO_ENCODER_CFG",
        "CONSIS_VIDEOSAUR_CKPT",
        "CONSIS_DINOV2_PATH",
        "CONSIS_TOKENIZER_PATH",
    ):
        monkeypatch.delenv(variable, raising=False)
    bundle = tmp_path / "bundle"
    video = bundle / "assets/teachers/videosaur.ckpt"
    video.parent.mkdir(parents=True)
    video.touch()
    monkeypatch.setenv("CONSIS_VIDEOSAUR_CKPT", str(tmp_path / "external.ckpt"))
    assert inference_paths(bundle, model)["consis_video_checkpoint"] == str(tmp_path / "external.ckpt")
    with pytest.raises(FileNotFoundError, match="config"):
        video_config_path("missing_custom.yaml")


def test_json_metadata_is_preferred_without_reading_pickle(checkpoint, tmp_path, monkeypatch):
    source, video = checkpoint
    output = tmp_path / "bundle"
    export(source, output, videosaur=video)
    (output / "metadata.pt").write_bytes(b"invalid pickle")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("release metadata must not load pickle"))
    config = restore_consis_checkpoint_config(get_config("pi05_libero_consis"), output)
    assert config.model.consis_version == 2
    assert json.loads((output / "assets/manifest.json").read_text())["global_step"] == 20000


def test_legacy_root_json_metadata_remains_supported(checkpoint, tmp_path):
    source, video = checkpoint
    output = tmp_path / "bundle"
    export(source, output, videosaur=video)
    (output / "assets/metadata.json").rename(output / "metadata.json")
    config = restore_consis_checkpoint_config(get_config("pi05_libero_consis"), output)
    assert config.model.consis_video_history_frames == 10
