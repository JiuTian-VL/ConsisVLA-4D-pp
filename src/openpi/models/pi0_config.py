import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    tokenizer_path: str | None = None
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    pytorch_compile_mode: str | None = "max-autotune"

    # Online Consis: full image grid + object-conditioned video history.
    use_consis: bool = False
    consis_version: int = 2
    consis_num_views: int = 2
    consis_siglip_tokens_per_view: int = 256
    consis_topk_tokens_per_view: int = 64
    consis_num_slots: int = 7
    consis_video_history_frames: int = 8
    consis_video_latent_dim: int = 128
    consis_video_encoder_cfg: str | None = None
    consis_video_checkpoint: str | None = None
    consis_dinov2_path: str | None = None
    consis_future_tokens_per_view: int = 16
    consis_future_vjepa_dim: int = 1408
    consis_current_depth_dim: int = 768
    consis_future_vjepa_loss_weight: float = 0.001
    consis_current_depth_loss_weight: float = 0.001
    consis_sampler_temperature: float = 1.0
    consis_alignment_groups: tuple[str, ...] = ("middle", "deep")
    consis_alignment_loss_weight: float = 0.001
    consis_alignment_hidden_dim: int = 4096
    consis_teacher_gate_hidden_dim: int = 128
    consis_alignment_use_pe: bool = True
    consis_vggt_weight_path: str | None = None
    consis_vggt_feature_dim: int = 2048
    consis_vggt_image_size: int = 518
    consis_teacher_batch_size: int = 2
    consis_future_frame_offset: int = 10
    consis_depth_root: str = "third_party/consisvla_rlds_builder"
    consis_depth_checkpoint: str = "assets/teachers/depth_anything_v2_vitb.pth"
    consis_vjepa_root: str = "third_party/vjepa2"
    consis_vjepa_checkpoint: str = "assets/teachers/vjepa2-ac-vitg.pt"

    @property
    def consis_image_keys(self) -> tuple[str, ...]:
        return ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")[: self.consis_num_views]

    @property
    def consis_video_tokens_per_view(self) -> int:
        return self.consis_num_slots * self.consis_video_history_frames

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.use_consis:
            if not self.pi05 or not self.discrete_state_input or self.consis_version != 2:
                raise ValueError("Consis v2 requires pi05=True and discrete_state_input=True.")
            if self.consis_num_views not in (2, 3) or self.consis_siglip_tokens_per_view != 256:
                raise ValueError("Consis requires two or three views with all 256 SigLIP patches per view.")
            if self.consis_num_slots != 7 or self.consis_video_history_frames < 1:
                raise ValueError("Consis requires seven slots and a positive history length.")
            if self.consis_topk_tokens_per_view != 64:
                raise ValueError("Consis selects exactly 64 patches for object pooling.")
            if self.pytorch_compile_mode is not None:
                raise ValueError("Online Consis requires pytorch_compile_mode=None.")
            if not self.consis_alignment_groups or len(set(self.consis_alignment_groups)) != len(
                self.consis_alignment_groups
            ):
                raise ValueError("Forcing groups must be nonempty and unique.")
            if any(group not in ("shallow", "middle", "deep") for group in self.consis_alignment_groups):
                raise ValueError("Forcing groups must be shallow, middle, or deep.")
            if self.consis_teacher_batch_size < 1 or self.consis_future_frame_offset < 1:
                raise ValueError("Teacher batch size and future offset must be positive.")
            if self.consis_vggt_image_size < 14 or self.consis_vggt_image_size % 14:
                raise ValueError("VGGT image size must be a positive multiple of 14.")
            if (
                self.consis_future_tokens_per_view < 1
                or int(self.consis_future_tokens_per_view**0.5) ** 2 != self.consis_future_tokens_per_view
            ):
                raise ValueError("World target token count must be a positive square.")
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

    def validate_alignment_resume(self, saved_model):
        if not saved_model.get("use_consis") or saved_model.get("consis_version") != self.consis_version:
            raise ValueError("Checkpoint uses an obsolete Consis/Spatial architecture; start a new experiment.")
        fields = (
            "paligemma_variant",
            "action_expert_variant",
            "action_dim",
            "action_horizon",
            "discrete_state_input",
            "consis_num_views",
            "consis_siglip_tokens_per_view",
            "consis_topk_tokens_per_view",
            "consis_num_slots",
            "consis_video_history_frames",
            "consis_video_latent_dim",
            "consis_future_tokens_per_view",
            "consis_current_depth_dim",
            "consis_future_vjepa_dim",
            "consis_alignment_groups",
            "consis_alignment_hidden_dim",
            "consis_teacher_gate_hidden_dim",
            "consis_vggt_feature_dim",
            "consis_future_frame_offset",
            "consis_alignment_use_pe",
        )
        for name in fields:
            value = saved_model.get(name)
            if name == "consis_alignment_groups" and value is not None:
                value = tuple(value)
            if value != getattr(self, name):
                raise ValueError(f"Cannot resume with a different {name}; start a new experiment.")

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        if self.use_consis:
            raise NotImplementedError("Online Consis is PyTorch-only; use scripts/train_pytorch.py.")
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        obs_kwargs = {}
        if self.use_consis:
            history = jax.ShapeDtypeStruct([batch_size, self.consis_video_history_frames, 3, 256, 256], jnp.float32)
            future = jax.ShapeDtypeStruct([batch_size, 3, 256, 256], jnp.float32)
            obs_kwargs.update(
                video_history=dict.fromkeys(self.consis_image_keys, history),
                future_images=dict.fromkeys(self.consis_image_keys, future),
                future_valid=jax.ShapeDtypeStruct([batch_size], jnp.bool_),
            )

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                **obs_kwargs,
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
