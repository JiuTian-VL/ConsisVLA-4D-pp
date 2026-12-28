import copy
import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers.models.gemma import modeling_gemma

import openpi.models.gemma as _gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class PI0Pytorch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pi05 = config.pi05

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )

        self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)
        self.use_consis = bool(getattr(config, "use_consis", False))

        if self.pi05:
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            self.state_proj = nn.Linear(config.action_dim, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        self.consis_view_names = ()
        if self.use_consis:
            from openpi.models_pytorch.consis.online_teachers import OnlineTeachers
            from openpi.models_pytorch.consis_pytorch import FeatureChangeHead
            from openpi.models_pytorch.consis_pytorch import GatedPolicyAggregation
            from openpi.models_pytorch.consis_pytorch import LearnedTeacherRoundWeighting
            from openpi.models_pytorch.consis_pytorch import ObjectGuidedHistoryFuser
            from openpi.models_pytorch.consis_pytorch import geometry_stage_layers

            self.consis_view_names = (
                ("main", "wrist") if config.consis_num_views == 2 else ("main", "left_wrist", "right_wrist")
            )
            width = self.paligemma_with_expert.paligemma.config.text_config.hidden_size
            depth = self.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers
            expert_width = action_expert_config.width
            self.consis_vision = ObjectGuidedHistoryFuser(config, width)
            self.alignment = nn.ModuleDict(
                {
                    group: GatedPolicyAggregation(
                        width, config.consis_alignment_hidden_dim, config.consis_vggt_feature_dim
                    )
                    for group in config.consis_alignment_groups
                }
            )
            self.teacher_fusion = nn.ModuleDict(
                {
                    group: LearnedTeacherRoundWeighting(
                        config.consis_vggt_feature_dim, config.consis_teacher_gate_hidden_dim
                    )
                    for group in config.consis_alignment_groups
                }
            )
            self._forcing_layers = {
                layer: group
                for group in config.consis_alignment_groups
                for layer in geometry_stage_layers(depth, group)
            }
            self.depth_expert = copy.deepcopy(self.paligemma_with_expert.gemma_expert.model)
            self.vjepa_expert = copy.deepcopy(self.paligemma_with_expert.gemma_expert.model)
            self.depth_predictors = nn.ModuleDict(
                {
                    view: FeatureChangeHead(expert_width, config.consis_current_depth_dim)
                    for view in self.consis_view_names
                }
            )
            self.vjepa_predictors = nn.ModuleDict(
                {
                    view: FeatureChangeHead(expert_width, config.consis_future_vjepa_dim)
                    for view in self.consis_view_names
                }
            )
            self._teachers = OnlineTeachers(config)
            self._forcing_features = {}
            self._forcing_targets = {}
            self._forcing_capture_count = 0

        torch.set_float32_matmul_precision("high")
        if config.pytorch_compile_mode is not None and not self.use_consis:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.pytorch_compile_mode)

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False
        self.last_loss_metrics: dict[str, torch.Tensor] = {}

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        if self.use_consis:
            self.depth_expert.gradient_checkpointing = True
            self.vjepa_expert.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for PI0Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        if self.use_consis:
            self.depth_expert.gradient_checkpointing = False
            self.vjepa_expert.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def initialize_change_experts_from_action_expert(self):
        if self.use_consis:
            action_state = self.paligemma_with_expert.gemma_expert.model.state_dict()
            self.depth_expert.load_state_dict(action_state, strict=True)
            self.vjepa_expert.load_state_dict(action_state, strict=True)
            logging.info("Initialized Consis depth/vjepa experts from PI05 action expert")

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks, *, dtype: torch.dtype | None = None):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        if dtype is None:
            dtype = torch.float32
        zero = torch.tensor(0.0, dtype=dtype, device=att_2d_masks.device)
        min_value = torch.tensor(torch.finfo(dtype).min, dtype=dtype, device=att_2d_masks.device)
        return torch.where(att_2d_masks_4d, zero, min_value)

    @staticmethod
    def _adarms_cond_for_norm(cond: torch.Tensor | None, norm: nn.Module) -> torch.Tensor | None:
        if cond is None:
            return None
        dense = getattr(norm, "dense", None)
        weight = getattr(dense, "weight", None)
        if weight is not None and cond.dtype != weight.dtype:
            return cond.to(dtype=weight.dtype)
        return cond

    def _preprocess_observation_obj(self, observation, *, train=True):
        return _preprocessing.preprocess_observation_pytorch(
            observation,
            train=train,
            preserve_spatial_geometry=self.use_consis,
            image_keys=self.config.consis_image_keys if self.use_consis else _preprocessing.IMAGE_KEYS,
        )

    def _preprocess_observation(self, observation, *, train=True):
        """Helper method to preprocess observation."""
        observation = self._preprocess_observation_obj(observation, train=train)
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def _time_condition(self, timestep: torch.Tensor) -> torch.Tensor:
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)
        x = self.time_mlp_in(time_emb)
        x = F.silu(x)
        x = self.time_mlp_out(x)
        return F.silu(x)

    def _build_object_guided_history_prefix(self, observation):
        """Build the shared prefix with the Object-Guided History Fuser (Eqs. 5, 22)."""
        views = self.config.consis_image_keys

        processed = self._preprocess_observation_obj(observation, train=self.training)
        current = torch.stack([processed.images[view] for view in views], dim=1)
        if current.shape[2] != 3:
            current = current.permute(0, 1, 4, 2, 3)
        view_mask = torch.stack([processed.image_masks[view] for view in views], dim=1)
        batch = current.shape[0]
        siglip = self._apply_checkpoint(self.paligemma_with_expert.embed_image, current.flatten(0, 1))
        siglip = siglip.reshape(batch, len(views), siglip.shape[1], siglip.shape[2])
        if observation.video_history is None:
            raise ValueError("Consis requires per-view raw RGB history; cached slots without masks are unsupported.")
        history = torch.stack([observation.video_history[view] for view in views], dim=1).to(current.device)
        slots, masks = self._teachers.encode_object_history(history)
        language = self.paligemma_with_expert.embed_language_tokens(processed.tokenized_prompt)
        language = language * math.sqrt(language.shape[-1])
        patch_masks = None
        if observation.image_patch_masks is not None:
            patch_masks = torch.stack([observation.image_patch_masks[view] for view in views], dim=1).to(current.device)
        siglip, fused, _ = self.consis_vision(
            siglip, slots, masks, language, processed.tokenized_prompt_mask, patch_masks=patch_masks
        )
        if self.training:
            if observation.future_images is None:
                raise ValueError("Consis training requires future RGB targets.")
            # Both endpoints use unjittered RGB and exactly the same teacher preprocessing.
            rgb = torch.stack([processed.alignment_images[view] for view in views], dim=1)
            future = torch.stack([observation.future_images[view] for view in views], dim=1).to(current.device)
            endpoints = torch.cat([history[:, :, -1], future], dim=0)
            depth_now, depth_future = self._teachers.encode_depth_features(endpoints).split(batch)
            jepa_now, jepa_future = self._teachers.encode_video_features(endpoints).split(batch)
            processed.depth_delta = (depth_future - depth_now).detach().unbind(1)
            processed.vjepa_delta = (jepa_future - jepa_now).detach().unbind(1)
            processed.compute_future_loss = view_mask.all(dim=1)
            if observation.future_valid is not None:
                processed.compute_future_loss &= observation.future_valid.reshape(batch).bool()
            frozen_geometry = self._teachers.encode_geometry_stages(rgb)
            self._forcing_targets = {}
            for group in self.config.consis_alignment_groups:
                target, _ = self.teacher_fusion[group](frozen_geometry[group])
                self._forcing_targets[group] = target
            self._forcing_view_masks = view_mask
            if patch_masks is not None:
                self._forcing_view_masks = view_mask[..., None] & patch_masks.bool()
        prefix = torch.cat([siglip.flatten(1, 2), fused.flatten(1, 2), language], dim=1).to(language.dtype)
        image_pad = view_mask[..., None].expand(-1, -1, 256).flatten(1, 2)
        fused_pad = view_mask[..., None].expand(-1, -1, self.config.consis_video_tokens_per_view).flatten(1, 2)
        pad = torch.cat([image_pad, fused_pad, processed.tokenized_prompt_mask], dim=1).bool()
        return prefix, pad, torch.zeros_like(pad), processed

    def _build_dual_space_attention_mask(self, prefix_pad, depth_pad, vjepa_pad, action_pad=None, action_att=None):
        """Enforce the Dual-Space Change Predictor attention graph (Eq. 28)."""
        prefix_len = prefix_pad.shape[1]
        masks = [prefix_pad, depth_pad, vjepa_pad]
        if action_pad is not None:
            masks.append(action_pad)
        pad = torch.cat(masks, dim=1)
        mask = torch.zeros(pad.shape[0], pad.shape[1], pad.shape[1], dtype=torch.bool, device=pad.device)
        mask[:, :prefix_len, :prefix_len] = True
        image_per = self.config.consis_siglip_tokens_per_view
        fused_per = self.config.consis_video_tokens_per_view
        query_per = self.config.consis_future_tokens_per_view
        views = len(self.consis_view_names)
        lang_start = views * (image_per + fused_per)
        if prefix_len < lang_start or depth_pad.shape[1] != views * query_per or vjepa_pad.shape != depth_pad.shape:
            raise ValueError("Consis prefix/world segment length mismatch.")
        for world_start in (prefix_len, prefix_len + depth_pad.shape[1]):
            for view in range(views):
                query = slice(world_start + view * query_per, world_start + (view + 1) * query_per)
                mask[:, query, view * image_per : (view + 1) * image_per] = True
                fused_start = views * image_per + view * fused_per
                mask[:, query, fused_start : fused_start + fused_per] = True
                mask[:, query, lang_start:prefix_len] = True
                mask[:, query, query] = True
        if action_pad is not None:
            start = prefix_len + depth_pad.shape[1] + vjepa_pad.shape[1]
            mask[:, start:, :prefix_len] = True
            mask[:, start:, start:] = make_att_2d_masks(action_pad, action_att)
        return mask & pad[:, :, None] & pad[:, None, :]

    def _accumulate_geometry_distillation_features(self, completed_layers, prefix_hidden):
        if not self.training or completed_layers not in self._forcing_layers:
            return
        group = self._forcing_layers[completed_layers]
        # SLA aligns only image-position states. Slot/time tokens have no single patch location.
        views = len(self.consis_view_names)
        student = prefix_hidden[:, : views * 256].reshape(prefix_hidden.shape[0], views, 256, prefix_hidden.shape[-1])
        projected = self._apply_checkpoint(self.alignment[group], student)
        self._forcing_features[group] = self._forcing_features.get(group, 0) + projected
        self._forcing_capture_count += 1

    def _predict_dual_space_changes_and_actions(
        self,
        prefix_embs: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        action_embs: torch.Tensor,
        action_pad_masks: torch.Tensor,
        action_att_masks: torch.Tensor,
        timestep: torch.Tensor,
        action_adarms_cond: torch.Tensor,
        depth_noise: torch.Tensor | None = None,
        vjepa_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Dual-Space Change Predictor world queries and the isolated action path (Eqs. 26-28)."""
        bsz = prefix_embs.shape[0]
        future_tokens = int(self.config.consis_future_tokens_per_view) * len(self.consis_view_names)
        expert_dim = self.action_in_proj.out_features
        if depth_noise is None:
            depth_noise = self.sample_noise((bsz, future_tokens, expert_dim), prefix_embs.device)
        if vjepa_noise is None:
            vjepa_noise = self.sample_noise((bsz, future_tokens, expert_dim), prefix_embs.device)
        depth_noise = depth_noise.to(device=prefix_embs.device, dtype=action_embs.dtype)
        vjepa_noise = vjepa_noise.to(device=prefix_embs.device, dtype=action_embs.dtype)
        depth_pad_masks = torch.ones(bsz, future_tokens, dtype=torch.bool, device=prefix_embs.device)
        vjepa_pad_masks = torch.ones(bsz, future_tokens, dtype=torch.bool, device=prefix_embs.device)
        att_2d_masks = self._build_dual_space_attention_mask(
            prefix_pad_masks,
            depth_pad_masks,
            vjepa_pad_masks,
            action_pad_masks,
            action_att_masks,
        )
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks, dtype=action_embs.dtype)
        pad_masks = torch.cat([prefix_pad_masks, depth_pad_masks, vjepa_pad_masks, action_pad_masks], dim=1)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        models = [
            self.paligemma_with_expert.paligemma.language_model,
            self.depth_expert,
            self.vjepa_expert,
            self.paligemma_with_expert.gemma_expert.model,
        ]
        inputs_embeds = [prefix_embs, depth_noise, vjepa_noise, action_embs]
        # depth/vjepa experts are copied from the PI05 action expert, whose RMSNorms
        # use AdaRMSNorm. They are pure transformer experts here, so feed a zero
        # condition instead of timestep modulation while preserving the same module
        # structure as the action expert.
        zero_future_cond = torch.zeros_like(action_adarms_cond)
        adarms_conds = [None, zero_future_cond, zero_future_cond, action_adarms_cond]
        layer_count = self.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers
        use_gradient_checkpointing = self.gradient_checkpointing_enabled and self.training

        def compute_layer_complete(layer_idx, layer_inputs, attention_mask, layer_position_ids, layer_adarms_conds):
            query_states = []
            key_states = []
            value_states = []
            gates = []
            for model_index, input_hidden_states in enumerate(layer_inputs):
                layer = models[model_index].layers[layer_idx]
                input_cond = self._adarms_cond_for_norm(layer_adarms_conds[model_index], layer.input_layernorm)
                hidden_states, gate = layer.input_layernorm(input_hidden_states, cond=input_cond)
                gates.append(gate)
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                query_states.append(layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                key_states.append(layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2))
                value_states.append(layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2))

            query_states = torch.cat(query_states, dim=2)
            key_states = torch.cat(key_states, dim=2)
            value_states = torch.cat(value_states, dim=2)
            dummy = torch.zeros(
                query_states.shape[0],
                query_states.shape[2],
                query_states.shape[-1],
                device=query_states.device,
                dtype=query_states.dtype,
            )
            cos, sin = self.paligemma_with_expert.paligemma.model.language_model.rotary_emb(dummy, layer_position_ids)
            query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                unsqueeze_dim=1,
            )
            scaling = self.paligemma_with_expert.paligemma.language_model.layers[layer_idx].self_attn.scaling
            att_output, _ = modeling_gemma.eager_attention_forward(
                self.paligemma_with_expert.paligemma.language_model.layers[layer_idx].self_attn,
                query_states,
                key_states,
                value_states,
                attention_mask,
                scaling,
            )
            head_dim = self.paligemma_with_expert.paligemma.language_model.layers[layer_idx].self_attn.head_dim
            att_output = att_output.reshape(query_states.shape[0], -1, 8 * head_dim)

            outputs = []
            start = 0
            for model_index, hidden_states in enumerate(layer_inputs):
                layer = models[model_index].layers[layer_idx]
                end = start + hidden_states.shape[1]
                layer_att_output = att_output[:, start:end]
                if layer_att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                    layer_att_output = layer_att_output.to(layer.self_attn.o_proj.weight.dtype)
                out_emb = layer.self_attn.o_proj(layer_att_output)
                out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[model_index])  # noqa: SLF001
                after_first_residual = out_emb.clone()
                post_cond = self._adarms_cond_for_norm(layer_adarms_conds[model_index], layer.post_attention_layernorm)
                out_emb, gate = layer.post_attention_layernorm(out_emb, cond=post_cond)
                if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                    out_emb = out_emb.to(dtype=torch.bfloat16)
                out_emb = layer.mlp(out_emb)
                out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)  # noqa: SLF001
                outputs.append(out_emb)
                start = end
            return outputs

        for layer_idx in range(layer_count):
            if use_gradient_checkpointing:
                inputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_layer_complete,
                    layer_idx,
                    inputs_embeds,
                    att_2d_masks_4d,
                    position_ids,
                    adarms_conds,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                inputs_embeds = compute_layer_complete(
                    layer_idx, inputs_embeds, att_2d_masks_4d, position_ids, adarms_conds
                )
            # Capture block outputs in the main autograd graph, not in a forward
            # hook that would fire again during activation recomputation.
            self._accumulate_geometry_distillation_features(layer_idx + 1, inputs_embeds[0])

        outputs = []
        for model_index, hidden_states in enumerate(inputs_embeds):
            norm_cond = self._adarms_cond_for_norm(adarms_conds[model_index], models[model_index].norm)
            out_emb, _ = models[model_index].norm(hidden_states, cond=norm_cond)
            outputs.append(out_emb)
        return outputs[1].to(dtype=torch.float32), outputs[2].to(dtype=torch.float32), outputs[3]

    def _get_feature_change_targets(self, observation, kind, device, dtype):
        """Read the detached future-minus-current targets (Eq. 25)."""
        return [value.to(device=device, dtype=dtype) for value in getattr(observation, f"{kind}_delta")]

    def _compute_feature_change_loss(
        self, preds: list[torch.Tensor], targets: list[torch.Tensor], compute_mask: torch.Tensor | None
    ) -> torch.Tensor:
        losses = []
        for pred, target in zip(preds, targets, strict=True):
            if pred.shape != target.shape:
                raise ValueError(f"Future target shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}")
            per_sample = (pred - target).pow(2).mean(dim=(-1, -2))
            if compute_mask is not None:
                mask = (
                    compute_mask.to(device=per_sample.device, dtype=torch.bool)
                    .reshape(per_sample.shape[0], -1)
                    .any(dim=1)
                )
                if not mask.any():
                    losses.append(per_sample.sum() * 0.0)
                    continue
                per_sample = per_sample[mask]
            losses.append(per_sample.mean())
        return torch.stack(losses).sum()

    def _compute_multi_level_geometry_distillation_loss(self):
        """Multi-Level Geometry Distiller, Sec. 4.2 / Eqs. 6-14."""
        from openpi.models_pytorch.consis_pytorch import geometry_alignment_loss

        if self._forcing_capture_count != len(self._forcing_layers):
            raise RuntimeError("Not all configured forcing layers were captured exactly once.")
        terms = []
        for group in self.config.consis_alignment_groups:
            term = geometry_alignment_loss(
                self._forcing_features[group], self._forcing_targets[group], self._forcing_view_masks
            )
            terms.append(term)
            self.last_loss_metrics[f"alignment_{group}_loss"] = term.detach()
        alignment = torch.stack(terms).mean()
        self.last_loss_metrics["alignment_loss"] = alignment.detach()
        return alignment

    def forward(self, observation, actions, noise=None, time=None) -> Tensor:
        if not self.use_consis:
            return self._forward_impl(observation, actions, noise=noise, time=time)
        if not self.training:
            raise RuntimeError("Consis forward is for training; use sample_actions for inference.")
        self._forcing_features = {}
        self._forcing_targets = {}
        self._forcing_capture_count = 0
        try:
            losses = self._forward_impl(observation, actions, noise=noise, time=time)
            alignment = self._compute_multi_level_geometry_distillation_loss()
            return losses + self.config.consis_alignment_loss_weight * alignment
        finally:
            self._forcing_features = {}
            self._forcing_targets = {}

    def _forward_impl(self, observation, actions, noise=None, time=None) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        if self.use_consis:
            prefix_embs, prefix_pad_masks, _, processed = self._build_object_guided_history_prefix(observation)
            state = processed.state

            if noise is None:
                noise = self.sample_noise(actions.shape, actions.device)

            if time is None:
                time = self.sample_time(actions.shape[0], actions.device)

            time_expanded = time[:, None, None]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
            u_t = noise - actions

            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
            if (
                self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

            future_tokens = int(self.config.consis_future_tokens_per_view) * len(self.consis_view_names)
            expert_dim = self.action_in_proj.out_features
            depth_noise = self.sample_noise((actions.shape[0], future_tokens, expert_dim), prefix_embs.device)
            vjepa_noise = self.sample_noise((actions.shape[0], future_tokens, expert_dim), prefix_embs.device)

            depth_out, vjepa_out, suffix_out = self._predict_dual_space_changes_and_actions(
                prefix_embs,
                prefix_pad_masks,
                suffix_embs,
                suffix_pad_masks,
                suffix_att_masks,
                time,
                adarms_cond,
                depth_noise=depth_noise,
                vjepa_noise=vjepa_noise,
            )

            suffix_out = suffix_out[:, -self.config.action_horizon :].to(dtype=torch.float32)
            v_t = self._apply_checkpoint(self.action_out_proj, suffix_out)
            action_loss = F.mse_loss(u_t, v_t, reduction="none")

            future_per = int(self.config.consis_future_tokens_per_view)
            depth_preds = []
            vjepa_preds = []
            for view_idx, view in enumerate(self.consis_view_names):
                start = view_idx * future_per
                end = start + future_per
                depth_preds.append(self.depth_predictors[view](depth_out[:, start:end]))
                vjepa_preds.append(self.vjepa_predictors[view](vjepa_out[:, start:end]))

            compute_mask = getattr(processed, "compute_future_loss", None)
            depth_targets = self._get_feature_change_targets(processed, "depth", depth_out.device, depth_preds[0].dtype)
            vjepa_targets = self._get_feature_change_targets(processed, "vjepa", vjepa_out.device, vjepa_preds[0].dtype)
            current_depth_loss = self._compute_feature_change_loss(depth_preds, depth_targets, compute_mask)
            vjepa_loss = self._compute_feature_change_loss(vjepa_preds, vjepa_targets, compute_mask)
            extra_loss = (
                float(self.config.consis_current_depth_loss_weight) * current_depth_loss
                + float(self.config.consis_future_vjepa_loss_weight) * vjepa_loss
            )
            self.last_loss_metrics = {
                "action_loss": action_loss.mean().detach(),
                "depth_delta_loss": current_depth_loss.detach(),
                "vjepa_delta_loss": vjepa_loss.detach(),
                "consis_extra_loss": extra_loss.detach(),
            }
            return action_loss + extra_loss

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks, dtype=suffix_embs.dtype)

        # Apply gradient checkpointing if enabled
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        if self.use_consis:
            prefix_embs, prefix_pad_masks, _, processed = self._build_object_guided_history_prefix(observation)
            state = processed.state
            if (
                self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

            prefix_att_masks = torch.zeros_like(prefix_pad_masks, dtype=torch.bool, device=prefix_pad_masks.device)
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks, dtype=prefix_embs.dtype)
            self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

            _, past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

            dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
            x_t = noise
            time = torch.tensor(1.0, dtype=torch.float32, device=device)
            while time >= -dt / 2:
                expanded_time = time.expand(bsize)
                v_t = self.denoise_step(
                    state,
                    prefix_pad_masks,
                    past_key_values,
                    x_t,
                    expanded_time,
                )
                x_t = x_t + dt * v_t
                time += dt
            return x_t

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks, dtype=prefix_embs.dtype)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        if self.use_consis:
            # Joint training places both world-query segments before actions.
            # Keep those RoPE positions even though inference omits the queries.
            prefix_offsets = (
                prefix_offsets + 2 * len(self.consis_view_names) * self.config.consis_future_tokens_per_view
            )
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks, dtype=suffix_embs.dtype)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)
