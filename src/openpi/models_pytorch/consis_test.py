"""CPU regression tests for the replacement Consis architecture."""

# ruff: noqa: SLF001, C408
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors.torch
import torch
from torch import nn

from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.consis.online_teachers import OnlineTeachers
from openpi.models_pytorch.consis.online_teachers import pool_patch_grid
from openpi.models_pytorch.consis.video_latent import VideoLatentEncoder
from openpi.models_pytorch.consis_pytorch import VIEWS
from openpi.models_pytorch.consis_pytorch import GatedPolicyAggregation
from openpi.models_pytorch.consis_pytorch import LearnedTeacherRoundWeighting
from openpi.models_pytorch.consis_pytorch import ObjectGuidedHistoryFuser
from openpi.models_pytorch.consis_pytorch import geometry_alignment_loss
from openpi.models_pytorch.consis_pytorch import geometry_stage_layers
from openpi.models_pytorch.consis_pytorch import pool_selected_patches_by_slot
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.policies.consis_policy import ConsisVideoHistoryInputs
from openpi.policies.policy_config import restore_consis_checkpoint_config
from openpi.training.config import get_config
from openpi.training.native_libero_dataset import NativeLiberoWindows
from openpi.training.native_libero_dataset import split_image_window


class FakeTeachers:
    def __init__(self, config):
        self.config = config
        self.calls = []

    def encode_object_history(self, history):
        self.calls.append("video")
        batch, views, time = history.shape[:3]
        slots = torch.arange(time * 7 * self.config.consis_video_latent_dim, device=history.device).float()
        slots = slots.reshape(1, 1, time, 7, -1).expand(batch, views, -1, -1, -1) / 100
        masks = torch.zeros(batch, views, 7, 14, 14, device=history.device)
        for column in range(14):
            masks[:, :, column // 2, :, column] = 1
        return slots, masks

    def encode_geometry_stages(self, rgb):
        self.calls.append("geometry")
        generator = torch.Generator(device=rgb.device).manual_seed(13)
        return {
            group: torch.randn(
                *rgb.shape[:2], 8, 256, self.config.consis_vggt_feature_dim, device=rgb.device, generator=generator
            )
            for group in self.config.consis_alignment_groups
        }

    def encode_depth_features(self, rgb):
        self.calls.append("depth")
        return rgb.mean(dim=(-3, -2, -1))[..., None, None].expand(
            -1, -1, self.config.consis_future_tokens_per_view, self.config.consis_current_depth_dim
        )

    def encode_video_features(self, rgb):
        self.calls.append("future")
        return 2 * rgb.mean(dim=(-3, -2, -1))[..., None, None].expand(
            -1, -1, self.config.consis_future_tokens_per_view, self.config.consis_future_vjepa_dim
        )


@pytest.fixture(params=[(2, 8), (2, 10), (3, 10)])
def tiny_model(monkeypatch, request):
    from transformers import GemmaConfig
    from transformers import GemmaForCausalLM
    from transformers import PaliGemmaConfig
    from transformers import PaliGemmaForConditionalGeneration

    def tiny_backbone(self, vlm_config, action_expert_config, use_adarms=None, precision="float32"):
        nn.Module.__init__(self)
        text = dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=16,
            vocab_size=128,
            hidden_activation="gelu_pytorch_tanh",
            use_adarms=False,
        )
        vision = dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=224,
            patch_size=14,
            projection_dim=64,
            vision_use_head=False,
        )
        self.paligemma = PaliGemmaForConditionalGeneration(
            PaliGemmaConfig(vision_config=vision, text_config=text, projection_dim=64, hidden_size=64, vocab_size=128)
        )
        self.gemma_expert = GemmaForCausalLM(GemmaConfig(**{**text, "use_adarms": True, "adarms_cond_dim": 64}))
        self.gemma_expert.model.embed_tokens = None
        with torch.no_grad():
            for name, parameter in self.gemma_expert.named_parameters():
                if name.endswith("dense.bias"):
                    parameter[128:].fill_(0.1)

    torch.set_num_threads(2)
    torch.manual_seed(17)
    monkeypatch.setattr(PaliGemmaWithExpertModel, "__init__", tiny_backbone)
    config = Pi0Config(
        pi05=True,
        use_consis=True,
        dtype="float32",
        pytorch_compile_mode=None,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=2,
        consis_alignment_hidden_dim=24,
        consis_teacher_gate_hidden_dim=8,
        consis_vggt_feature_dim=16,
        consis_current_depth_dim=8,
        consis_future_vjepa_dim=12,
        consis_future_tokens_per_view=4,
        consis_video_latent_dim=8,
        consis_num_views=request.param[0],
        consis_video_history_frames=request.param[1],
    )
    model = PI0Pytorch(config)
    model._teachers = FakeTeachers(config)
    return model


def observation(history_frames=8, num_views=2):
    views = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")[:num_views]
    return Observation(
        images={view: torch.zeros(1, 3, 224, 224) for view in views},
        image_masks={view: torch.ones(1, dtype=torch.bool) for view in views},
        state=torch.zeros(1, 32),
        tokenized_prompt=torch.tensor([[1, 2, 3]]),
        tokenized_prompt_mask=torch.ones(1, 3, dtype=torch.bool),
        video_history={view: torch.full((1, history_frames, 3, 32, 32), 0.75) for view in views},
        future_images={view: torch.full((1, 3, 32, 32), 0.25) for view in views},
        future_valid=torch.ones(1, dtype=torch.bool),
    )


def test_slot_pooling_mean_empty_slots_and_frozen_assignments():
    patches = torch.tensor([[[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]]], requires_grad=True)
    indices = torch.tensor([[0, 1, 255]])
    masks = torch.zeros(1, 7, 16, 16)
    masks[:, 0] = 1
    masks[:, 0, -1, -1] = 0
    masks[:, 1, -1, -1] = 1
    masks.requires_grad_()
    pooled = pool_selected_patches_by_slot(patches, indices, masks)
    torch.testing.assert_close(pooled[0, 0], torch.tensor([3.0, 6.0]))
    torch.testing.assert_close(pooled[0, 1], patches[0, 2])
    assert torch.count_nonzero(pooled[:, 2:]) == 0
    pooled.sum().backward()
    assert patches.grad.abs().sum() > 0
    assert masks.grad is None


def test_all_patches_retained_and_each_slot_receives_same_pooled_current_feature(tiny_model):
    adapter = tiny_model.consis_vision
    views = tiny_model.config.consis_num_views
    image = torch.randn(1, views, 256, 64, requires_grad=True)
    frames = tiny_model.config.consis_video_history_frames
    slots = torch.randn(1, views, frames, 7, 8)
    masks = torch.zeros(1, views, 7, 16, 16)
    masks[:, :, 0] = 1  # slots 1..6 have zero selected image patches
    joined = []
    hook = adapter.video_projector[0].register_forward_pre_hook(lambda module, args: joined.append(args[0]))
    kept, fused, indices = adapter(image, slots, masks, torch.randn(1, 3, 64), torch.ones(1, 3, dtype=torch.bool))
    hook.remove()
    assert kept is image
    assert fused.shape == (1, views, frames * 7, 64)
    assert indices.shape == (1, views, 64)
    for view in range(views):
        mean = image[:, view].gather(1, indices[:, view, :, None].expand(-1, -1, 64)).mean(dim=1)
        torch.testing.assert_close(joined[view][:, 0, :, :64], mean[:, None].expand(-1, frames, -1))
        assert torch.count_nonzero(joined[view][:, 1:, :, :64]) == 0
        torch.testing.assert_close(joined[view][..., 64:], slots[:, view].permute(0, 2, 1, 3))
    fused.square().mean().backward()
    assert image.grad.abs().sum() > 0


def test_sla_gate_formula_and_trainable_teacher_weights():
    student_head = GatedPolicyAggregation(8, 12, 16)
    layers = [torch.randn(1, 2, 256, 8, requires_grad=True) for _ in range(6)]
    fused = sum(student_head(x) for x in layers)
    expected = sum(torch.sigmoid(student_head.gate(x)) * student_head.projector(student_head.norm(x)) for x in layers)
    torch.testing.assert_close(fused, expected)
    teacher = torch.randn(1, 2, 8, 256, 16, requires_grad=True)
    teacher_head = LearnedTeacherRoundWeighting(16, 8)
    target, weights = teacher_head(teacher)
    torch.testing.assert_close(weights.sum(dim=2), torch.ones(1, 2))
    geometry_alignment_loss(fused, target, torch.ones(1, 2, dtype=torch.bool)).backward()
    assert all(x.grad is not None and x.grad.abs().sum() > 0 for x in layers)
    assert student_head.gate.weight.grad.abs().sum() > 0
    assert teacher_head.scorer[-1].weight.grad.abs().sum() > 0
    assert teacher.grad is None


def test_thirds_and_registry_replacement():
    config = get_config("pi05_libero_consis").model
    assert config.use_consis
    assert config.consis_video_history_frames == 10
    assert config.consis_video_tokens_per_view == 70
    assert config.consis_topk_tokens_per_view == 64
    assert config.consis_siglip_tokens_per_view == 256
    assert config.consis_alignment_groups == ("middle", "deep")
    assert geometry_stage_layers(18, "middle") == tuple(range(7, 13))
    assert geometry_stage_layers(18, "deep") == tuple(range(13, 19))
    assert geometry_stage_layers(24, "deep") == tuple(range(17, 25))
    with pytest.raises(ValueError, match="not found"):
        get_config("pi05_libero_spatial_forcing")
    with pytest.raises(ValueError, match="obsolete"):
        config.validate_alignment_resume({"use_consis": True})
    config.validate_alignment_resume(dataclasses.asdict(config))


def test_prefix_targets_and_world_attention(tiny_model):
    model = tiny_model.train()
    prefix, pad, _, processed = model._build_object_guided_history_prefix(
        observation(tiny_model.config.consis_video_history_frames, tiny_model.config.consis_num_views)
    )
    views = model.config.consis_num_views
    assert prefix.shape == (1, views * (256 + model.config.consis_video_tokens_per_view) + 3, 64)
    for delta in processed.depth_delta:
        torch.testing.assert_close(delta, torch.full((1, 4, 8), -0.5))
    for delta in processed.vjepa_delta:
        torch.testing.assert_close(delta, torch.full((1, 4, 12), -1.0))
    world_len = views * model.config.consis_future_tokens_per_view
    world = torch.ones(1, world_len, dtype=torch.bool)
    action = torch.ones(1, 2, dtype=torch.bool)
    mask = model._build_dual_space_attention_mask(pad, world, world, action, action)
    p = prefix.shape[1]
    for start in (p, p + world_len):
        for view in range(views):
            row = start + view * 4
            assert mask[0, row, view * 256 : (view + 1) * 256].all()
            other = (view + 1) % views
            assert not mask[0, row, other * 256 : (other + 1) * 256].any()
            fused_per = model.config.consis_video_tokens_per_view
            assert mask[0, row, views * 256 + view * fused_per : views * 256 + (view + 1) * fused_per].all()
    assert mask[0, -1, :p].all()
    assert not mask[0, -1, p : p + 2 * world_len].any()
    assert not mask[0, :p, p:].any()


@pytest.mark.parametrize("checkpointing", [False, True])
def test_joint_backward_reaches_both_forcing_groups_and_world_experts(tiny_model, checkpointing):
    model = tiny_model.train()
    if checkpointing:
        model.gradient_checkpointing_enable()
    loss = model(
        observation(tiny_model.config.consis_video_history_frames, tiny_model.config.consis_num_views),
        torch.randn(1, 2, 32),
    ).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert model._forcing_capture_count == 4  # two middle + two deep, no checkpoint duplicate capture
    for group in ("middle", "deep"):
        assert model.alignment[group].projector[0].weight.grad.abs().sum() > 0
        assert model.alignment[group].gate.weight.grad.abs().sum() > 0
        assert model.teacher_fusion[group].scorer[-1].weight.grad.abs().sum() > 0
    for expert in (model.depth_expert, model.vjepa_expert):
        assert expert.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    assert model.consis_vision.video_projector[0].weight.grad.abs().sum() > 0
    assert (
        model.paligemma_with_expert.paligemma.vision_tower.vision_model.encoder.layers[0]
        .self_attn.q_proj.weight.grad.abs()
        .sum()
        > 0
    )
    assert model._forcing_features == model._forcing_targets == {}
    assert {
        "alignment_middle_loss",
        "alignment_deep_loss",
        "depth_delta_loss",
        "vjepa_delta_loss",
    } <= model.last_loss_metrics.keys()


def test_missing_future_frame_masks_both_delta_losses(tiny_model):
    obs = observation(tiny_model.config.consis_video_history_frames, tiny_model.config.consis_num_views).replace(
        future_valid=torch.zeros(1, dtype=torch.bool)
    )
    tiny_model.train()(obs, torch.zeros(1, 2, 32)).mean().backward()
    assert tiny_model.last_loss_metrics["depth_delta_loss"] == 0
    assert tiny_model.last_loss_metrics["vjepa_delta_loss"] == 0


def test_inference_uses_only_history_and_checkpoint_roundtrip(tiny_model, tmp_path):
    model = tiny_model.eval()
    obs = observation(tiny_model.config.consis_video_history_frames, tiny_model.config.consis_num_views).replace(
        future_images=None, future_valid=None
    )
    noise = torch.randn(1, 2, 32)
    result = model.sample_actions("cpu", obs, noise=noise, num_steps=1)
    assert result.shape == noise.shape
    assert torch.isfinite(result).all()
    assert set(model._teachers.calls) == {"video"}
    path = tmp_path / "model.safetensors"
    safetensors.torch.save_model(model, path)
    safetensors.torch.load_model(model, path, strict=True)
    torch.testing.assert_close(model.sample_actions("cpu", obs, noise=noise, num_steps=1), result)
    assert not any(name.startswith("_teachers.") or "dino_encoder" in name for name in model.state_dict())


def test_joint_action_matches_prefix_cache_inference(tiny_model):
    model = tiny_model.eval()
    with torch.no_grad():
        prefix, pad, _, processed = model._build_object_guided_history_prefix(
            observation(tiny_model.config.consis_video_history_frames, tiny_model.config.consis_num_views).replace(
                future_images=None
            )
        )
        noise, time = torch.randn(1, 2, 32), torch.tensor([0.4])
        suffix, suffix_pad, suffix_att, cond = model.embed_suffix(processed.state, noise, time)
        _, _, output = model._predict_dual_space_changes_and_actions(
            prefix, pad, suffix, suffix_pad, suffix_att, time, cond
        )
        joint = model.action_out_proj(output[:, -2:].float())
        mask = model._prepare_attention_masks_4d(make_att_2d_masks(pad, torch.zeros_like(pad)), dtype=prefix.dtype)
        _, cache = model.paligemma_with_expert(
            attention_mask=mask, position_ids=pad.cumsum(dim=1) - 1, inputs_embeds=[prefix, None], use_cache=True
        )
        cached = model.denoise_step(processed.state, pad, cache, noise, time)
    torch.testing.assert_close(cached, joint, atol=1e-5, rtol=1e-5)


def test_episode_windows_keep_future_padding_validity():
    frames = np.arange(9)
    current, history, _ = split_image_window(frames, [True] * 5 + [False] * 4, 8)
    assert current == 7
    np.testing.assert_array_equal(history, [5, 6, 7, 7, 7, 7, 7, 7])
    item = dict.fromkeys(("image", "wrist_image"), frames)
    item.update({f"{key}_is_pad": np.array([False] * 8 + [True]) for key in ("image", "wrist_image")})
    assert not NativeLiberoWindows([item], 8)[0]["future_valid"]


@pytest.mark.parametrize("history_frames", [8, 10])
def test_policy_history_uses_current_frame_padding(history_frames):
    frames = np.full((3, 16, 16, 3), 127, dtype=np.uint8)
    out = ConsisVideoHistoryInputs(history_frames=history_frames)(
        dict(**{"observation/video_history": frames, "observation/wrist_video_history": frames})
    )
    assert out["video_history"][VIEWS[0]].shape == (history_frames, 3, 16, 16)
    np.testing.assert_allclose(out["video_history"][VIEWS[0]], 127 / 255)


def test_checkpoint_metadata_restores_consis_contract(tmp_path):
    config = get_config("pi05_libero_consis")
    saved = dataclasses.asdict(config)
    saved["pytorch_training_precision"] = "float32"
    torch.save({"config": saved}, tmp_path / "metadata.pt")
    restored = restore_consis_checkpoint_config(config, tmp_path)
    assert restored.model.dtype == "float32"
    assert restored.model.consis_video_history_frames == 10
    assert restored.model.consis_video_tokens_per_view == 70
    saved["model"]["consis_version"] = 1
    torch.save({"config": saved}, tmp_path / "metadata.pt")
    with pytest.raises(ValueError, match="current Consis"):
        restore_consis_checkpoint_config(config, tmp_path)


def test_vggt_collects_all_group_layers_once_per_microbatch():
    config = get_config("pi05_libero_consis").model
    manager = OnlineTeachers(dataclasses.replace(config, consis_teacher_batch_size=1, consis_vggt_image_size=28))
    calls = []

    class FakeGeometry:
        def __call__(self, rgb):
            calls.append(rgb.shape[0])
            return [torch.full((*rgb.shape[:2], 5, 16), float(i)) for i in range(24)], 1, None

    manager._get_vggt = lambda device: FakeGeometry()
    result = manager.encode_geometry_stages(torch.rand(2, 2, 3, 28, 28))
    assert calls == [1, 1]
    assert result["middle"].shape == (2, 2, 8, 256, 16)
    assert result["deep"].shape == (2, 2, 8, 256, 16)
    # PE is the same for both groups; differences reflect completed VGGT rounds.
    torch.testing.assert_close(result["deep"] - result["middle"], torch.full_like(result["deep"], 8))


@pytest.mark.parametrize("history_frames", [8, 10])
def test_video_encoder_returns_current_frame_grouper_masks(history_frames):
    encoder = VideoLatentEncoder(device="cpu", num_frames=history_frames)
    assert encoder.num_frames == history_frames
    masks = torch.zeros(1, history_frames, 7, 196)
    masks[:, -1, 2] = 1
    encoder.model = SimpleNamespace(
        encoder=lambda video: {"features": torch.ones(1, history_frames, 196, 4)},
        initializer=lambda batch_size: torch.zeros(batch_size, 7, 8),
        processor=lambda initial, features: {
            "state": torch.ones(1, history_frames, 7, 8),
            "corrector": {"masks": masks},
        },
    )
    slots, current = encoder.encode_tensor(torch.zeros(1, history_frames, 3, 196, 196), return_masks=True)
    assert slots.shape == (1, history_frames, 7, 8)
    assert current.shape == (1, 7, 14, 14)
    assert current[:, 2].eq(1).all()


def test_world_pool_is_spatial_not_flat():
    grid = torch.arange(16).float().reshape(1, 16, 1)
    torch.testing.assert_close(pool_patch_grid(grid, 4).flatten(), torch.tensor([2.5, 4.5, 10.5, 12.5]))


def test_policy_history_overrides_video_inference_config(monkeypatch):
    def load_with_old_default(self, config_path):
        self.num_frames = 8
        return nn.Identity()

    monkeypatch.setattr(VideoLatentEncoder, "_load_model", load_with_old_default)
    encoder = VideoLatentEncoder("unused.yaml", device="cpu", num_frames=10)
    assert encoder.num_frames == 10


def test_letterbox_padding_is_excluded_from_topk_and_forcing(tiny_model):
    model = tiny_model
    views = model.config.consis_num_views
    image = torch.randn(1, views, 256, 64)
    slots, masks = model._teachers.encode_object_history(
        torch.zeros(1, views, model.config.consis_video_history_frames, 3, 32, 32)
    )
    valid = torch.zeros(1, views, 16, 16, dtype=torch.bool)
    valid[:, :, 2:14] = True
    valid = valid.flatten(2)
    _, _, indices = model.consis_vision(
        image, slots, masks, torch.randn(1, 3, 64), torch.ones(1, 3, dtype=torch.bool), patch_masks=valid
    )
    assert valid.gather(2, indices).all()
    student = torch.ones(1, views, 256, 8, requires_grad=True)
    teacher = student.detach().clone()
    teacher[~valid] *= -1
    assert geometry_alignment_loss(student, teacher, valid) < 1e-6
    assert geometry_alignment_loss(student, teacher, torch.ones(1, views, dtype=torch.bool)) > 0.4


def test_robotwin_data_preserves_three_cameras_and_checkpoint_action_conventions(monkeypatch, tmp_path):
    from openpi import transforms
    from openpi.training.config import ModelTransformFactory
    from openpi.training.config import NativeRoboTwinConsisDataConfig

    config = get_config("pi05_robotwin_consis")
    assert config.model.consis_num_views == 3
    assert config.model.action_horizon == 50
    import os

    assert config.pytorch_weight_path == os.environ.get("BASE_WEIGHT_DIR", "assets/base/pi05_base_pytorch")
    monkeypatch.setattr(ModelTransformFactory, "__call__", lambda self, model: transforms.Group())
    data_config = NativeRoboTwinConsisDataConfig(repo_id="unused").create(tmp_path, config.model)
    views = config.model.consis_image_keys
    raw = {
        key: np.full((3, 12, 16), index / 4, dtype=np.float32)
        for index, key in enumerate(data_config.image_sequence_keys)
    }
    state = np.arange(14, dtype=np.float32)
    actions = np.full((50, 14), 20.0, dtype=np.float32)
    raw.update(
        {
            "observation.state": state,
            "action": actions.copy(),
            "prompt": "move both arms",
            "video_history": {view: np.ones((10, 3, 12, 16), dtype=np.float32) for view in views},
            "future_images": {view: np.ones((3, 12, 16), dtype=np.float32) for view in views},
            "future_valid": np.array(1, dtype=bool),
        }
    )
    repacked = transforms.compose(data_config.repack_transforms.inputs)(raw)
    result = transforms.compose(data_config.data_transforms.inputs)(repacked)
    assert tuple(result["image"]) == views
    np.testing.assert_array_equal(result["state"], state)
    expected = actions.copy()
    for index in list(range(6)) + list(range(7, 13)):
        expected[:, index] -= state[index]
    np.testing.assert_allclose(result["actions"], expected)
    np.testing.assert_array_equal(result["actions"][:, [6, 13]], actions[:, [6, 13]])
    assert all(value.sum() == 192 for value in result["image_patch_masks"].values())
    for view in views:
        history = result["video_history"][view]
        assert history.shape == (10, 3, 256, 256)
        assert history[:, :, :32].max() == 0
        assert history[:, :, 32:224].min() == 1
        assert result["future_images"][view].shape == (3, 256, 256)
    assert data_config.use_quantile_norm
    assert data_config.action_sequence_keys == ("action",)


def test_three_camera_episode_windows_keep_view_correspondence():
    config = get_config("pi05_robotwin_consis")
    keys = tuple("observation.images." + name for name in ("cam_high", "cam_left_wrist", "cam_right_wrist"))
    record = {key: np.arange(11) + index * 100 for index, key in enumerate(keys)}
    record.update({key + "_is_pad": np.zeros(11, dtype=bool) for key in keys})
    record[keys[-1] + "_is_pad"][-1] = True
    windows = NativeLiberoWindows([record], 10, image_keys=keys, view_keys=config.model.consis_image_keys)
    result = windows[0]
    assert not result["future_valid"]
    for index, view in enumerate(config.model.consis_image_keys):
        assert result["video_history"][view][-1] == index * 100 + 9
        assert result["future_images"][view] == index * 100 + 10


@pytest.mark.parametrize("layout", ["training", "release"])
def test_robotwin_policy_unnormalizes_state_before_restoring_absolute_joints(monkeypatch, tmp_path, layout):
    from openpi import transforms
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from openpi.training.config import ModelTransformFactory

    config = get_config("pi05_robotwin_consis")
    torch.save({"config": dataclasses.asdict(config)}, tmp_path / "metadata.pt")
    (tmp_path / "model.safetensors").touch()
    stats = {
        "state": normalize.NormStats(mean=np.zeros(14), std=np.ones(14), q01=np.zeros(14), q99=np.full(14, 10.0)),
        "actions": normalize.NormStats(mean=np.zeros(14), std=np.ones(14), q01=-np.ones(14), q99=np.ones(14)),
    }
    if layout == "release":
        import json

        (tmp_path / "assets").mkdir()
        (tmp_path / "assets/metadata.json").write_text(
            json.dumps(
                {
                    "config": {
                        "model": dataclasses.asdict(config.model),
                        "data": {
                            "assets": {"asset_id": config.data.assets.asset_id},
                            "adapt_to_pi": config.data.adapt_to_pi,
                            "use_delta_joint_actions": config.data.use_delta_joint_actions,
                        },
                    }
                }
            )
        )
        (tmp_path / "metadata.pt").unlink()
        normalize.save(tmp_path / "assets", stats)
    else:
        normalize.save(tmp_path / "assets" / config.data.assets.asset_id, stats)
    model = SimpleNamespace(paligemma_with_expert=SimpleNamespace(to_bfloat16_for_selected_params=lambda dtype: None))
    monkeypatch.setattr(Pi0Config, "load_pytorch", lambda self, train_config, weight_path: model)
    monkeypatch.setattr(ModelTransformFactory, "__call__", lambda self, model: transforms.Group())
    monkeypatch.setattr(policy_config._policy, "Policy", lambda model, **kwargs: SimpleNamespace(**kwargs))
    policy = policy_config.create_trained_policy(config, tmp_path, pytorch_device="cpu")
    state = np.full(14, 5.0, dtype=np.float32)
    action = np.zeros((50, 14), dtype=np.float32)
    normalized = transforms.Normalize(stats, use_quantiles=True)({"state": state, "actions": action})
    normalized = transforms.PadStatesAndActions(32)(normalized)
    output = transforms.compose(policy.output_transforms)(normalized)
    expected = np.full((50, 14), 5.0, dtype=np.float32)
    expected[:, [6, 13]] = 0
    np.testing.assert_allclose(output["actions"], expected, atol=2e-6)


def test_paper_module_names_preserve_checkpoint_parameter_prefixes(tiny_model):
    """Paper-facing Python names must not rename safetensors parameter keys."""
    assert isinstance(tiny_model.consis_vision, ObjectGuidedHistoryFuser)
    keys = tiny_model.state_dict().keys()
    required = {
        "consis_vision.video_projector.0.weight",
        "alignment.middle.gate.weight",
        "teacher_fusion.deep.scorer.0.weight",
        "depth_predictors.main.net.0.weight",
        "vjepa_predictors.main.net.3.weight",
    }
    assert required <= keys
    assert not any(key.startswith(("history_fuser.", "geometry_distiller.", "change_predictor.")) for key in keys)
