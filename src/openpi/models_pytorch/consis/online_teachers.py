"""Lazy, frozen online encoders, kept outside the policy state dict and DDP."""

import contextlib
import math
from pathlib import Path
import sys
import warnings

import torch
import torch.nn.functional as F  # noqa: N812

from openpi.models_pytorch.consis.video_latent import VideoLatentEncoder
from openpi.models_pytorch.consis_pytorch import geometry_stage_layers
from openpi.models_pytorch.consis_pytorch import resample_geometry_teacher_grid


def pool_patch_grid(tokens, output_tokens, *, grid=None):
    side = math.isqrt(output_tokens)
    if side * side != output_tokens:
        raise ValueError("World target token count must be a square.")
    if grid is None:
        height = width = math.isqrt(tokens.shape[-2])
    else:
        height, width = grid
    if height * width != tokens.shape[-2]:
        raise ValueError("Patch grid does not match token count.")
    shape = tokens.shape
    spatial = tokens.reshape(-1, height, width, shape[-1]).permute(0, 3, 1, 2).float()
    pooled = F.adaptive_avg_pool2d(spatial, (side, side)).flatten(2).transpose(1, 2)
    return pooled.reshape(*shape[:-2], output_tokens, shape[-1])


def normalized_rgb(images, size, *, mode="bicubic"):
    """RGB tensors in [0,1]; deterministic preprocessing shared across windows."""
    images = images.float()
    if images.shape[-2:] != (size, size):
        images = F.interpolate(images, size=(size, size), mode=mode, align_corners=False, antialias=True)
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (images - mean) / std


class OnlineTeachers:
    """Plain Python owner: frozen encoders are not registered as policy modules.

    Models are constructed once per rank on first use. No CUDA work happens in
    dataset workers, and eval policy creation does not load training teachers.
    """

    def __init__(self, config):
        self.config = config
        self._models = {}
        self._vjepa_warning_filter_installed = False

    @staticmethod
    def _freeze(model, device):
        model.requires_grad_(requires_grad=False)
        return model.eval().to(device)

    @staticmethod
    def _autocast(device):
        return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()

    def _get_video(self, device):
        if "video" not in self._models:
            encoder = VideoLatentEncoder(
                self.config.consis_video_encoder_cfg,
                device=device,
                num_frames=self.config.consis_video_history_frames,
                checkpoint_path=self.config.consis_video_checkpoint,
                dinov2_path=self.config.consis_dinov2_path,
            )
            if encoder.model is None:
                raise ValueError("Online Consis requires consis_video_encoder_cfg.")
            self._freeze(encoder.model, device)
            self._models["video"] = encoder
        return self._models["video"]

    def _get_vggt(self, device):
        if "vggt" not in self._models:
            from openpi.models_pytorch.consis.vendor_vggt.models.aggregator import Aggregator

            checkpoint = self.config.consis_vggt_weight_path
            if not checkpoint:
                raise ValueError("Training requires consis_vggt_weight_path.")
            # Match the official checkpoint's positional table; it interpolates for 224px input.
            model = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
            state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
            state = state.get("state_dict", state)
            state = {key.removeprefix("module."): value for key, value in state.items()}
            state = {
                key.removeprefix("aggregator."): value for key, value in state.items() if key.startswith("aggregator.")
            }
            # Fail on incomplete/mismatched teachers instead of silently using random parameters.
            model.load_state_dict(state, strict=True)
            self._models["vggt"] = self._freeze(model, device)
        return self._models["vggt"]

    def _get_depth(self, device):
        if "depth" not in self._models:
            sys.path.insert(0, str(Path(self.config.consis_depth_root).resolve()))
            from Depth_Anything_V2.depth_anything_v2.dpt import DepthAnythingV2

            model = DepthAnythingV2(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
            model.load_state_dict(
                torch.load(self.config.consis_depth_checkpoint, map_location="cpu", weights_only=True)
            )
            self._models["depth"] = self._freeze(model, device)
        return self._models["depth"]

    def _get_vjepa(self, device):
        if "vjepa" not in self._models:
            sys.path.insert(0, str(Path(self.config.consis_vjepa_root).resolve()))
            from src.models.vision_transformer import vit_giant_xformers

            # Construct only the encoder, not the unused action-conditioned predictor.
            model = vit_giant_xformers(
                patch_size=16,
                img_size=(256, 256),
                num_frames=64,
                tubelet_size=2,
                use_sdpa=True,
                use_SiLU=False,
                wide_SiLU=True,
                uniform_power=False,
                use_rope=True,
            )
            checkpoint = torch.load(
                self.config.consis_vjepa_checkpoint, map_location="cpu", mmap=True, weights_only=False
            )
            state = {
                key.removeprefix("module.").removeprefix("backbone."): value
                for key, value in checkpoint["encoder"].items()
            }
            model.load_state_dict(state, strict=True)
            self._models["vjepa"] = self._freeze(model, device)
        return self._models["vjepa"]

    @torch.no_grad()
    def encode_object_history(self, history):
        batch, views, time, channels, height, width = history.shape
        encoder = self._get_video(history.device)
        if time != encoder.num_frames:
            raise ValueError(f"VideoSAUR expects {encoder.num_frames} frames, got {time}.")
        clips = normalized_rgb(history.reshape(-1, channels, height, width), encoder.input_size, mode="bilinear")
        clips = clips.reshape(batch * views, time, channels, encoder.input_size, encoder.input_size)
        slots, masks = [], []
        for chunk in clips.split(self.config.consis_teacher_batch_size):
            with self._autocast(history.device):
                # clone outside encode_tensor's inference_mode, for trainable projections.
                state, mask = encoder.encode_tensor(chunk, return_masks=True)
                slots.append(state.clone().float())
                masks.append(mask.clone().float())
        state = torch.cat(slots).reshape(batch, views, time, -1, self.config.consis_video_latent_dim)
        mask = torch.cat(masks)
        return state, mask.reshape(batch, views, *mask.shape[1:])

    @torch.no_grad()
    def encode_geometry_stages(self, current_rgb):
        model = self._get_vggt(current_rgb.device)
        size = self.config.consis_vggt_image_size
        if current_rgb.shape[-2:] != (size, size):
            batch, views, channels, height, width = current_rgb.shape
            current_rgb = F.interpolate(
                current_rgb.reshape(batch * views, channels, height, width).float(),
                size=(size, size),
                mode="bicubic",
                align_corners=False,
            ).reshape(batch, views, channels, size, size)
        groups = self.config.consis_alignment_groups
        rounds = {group: geometry_stage_layers(24, group) for group in groups}
        features = {group: [] for group in groups}
        for chunk in current_rgb.split(self.config.consis_teacher_batch_size):
            with self._autocast(current_rgb.device):
                outputs, patch_start, _ = model(chunk.contiguous())
                if len(outputs) != 24:
                    raise ValueError("Consis forcing expects 24 VGGT rounds.")
                # Resample while frozen and microbatched; never retain 16 full 37x37 grids.
                for group in groups:
                    features[group].append(
                        torch.stack(
                            [
                                resample_geometry_teacher_grid(
                                    outputs[index - 1][:, :, patch_start:], use_pe=self.config.consis_alignment_use_pe
                                )
                                for index in rounds[group]
                            ],
                            dim=2,
                        )
                    )
                del outputs
        return {group: torch.cat(chunks) for group, chunks in features.items()}

    @torch.no_grad()
    def encode_depth_features(self, current_rgb):
        batch, views = current_rgb.shape[:2]
        model = self._get_depth(current_rgb.device)
        size = int(model.pretrained.patch_embed.img_size[0])
        images = normalized_rgb(current_rgb.flatten(0, 1), size)
        outputs = []
        for chunk in images.split(self.config.consis_teacher_batch_size):
            with self._autocast(current_rgb.device):
                # Same last-layer patch latent as the existing extract_features helper.
                tokens = model.pretrained.get_intermediate_layers(
                    chunk, [model.intermediate_layer_idx[model.encoder][-1]], return_class_token=True
                )[-1][0]
                outputs.append(pool_patch_grid(tokens, self.config.consis_future_tokens_per_view))
        return torch.cat(outputs).reshape(batch, views, self.config.consis_future_tokens_per_view, -1)

    @torch.no_grad()
    def encode_video_features(self, future_rgb):
        if not self._vjepa_warning_filter_installed:
            # Install once: repeatedly entering catch_warnings invalidates
            # other libraries' "warn once" registries and makes them spam.
            # Keep the external encoder's kernel policy and other warnings.
            warnings.filterwarnings(
                "ignore",
                message=r"`torch\.backends\.cuda\.sdp_kernel\(\)` is deprecated\.",
                category=FutureWarning,
            )
            self._vjepa_warning_filter_installed = True
        batch, views = future_rgb.shape[:2]
        model = self._get_vjepa(future_rgb.device)
        images = normalized_rgb(future_rgb.flatten(0, 1), 256)
        outputs = []
        for chunk in images.split(self.config.consis_teacher_batch_size):
            clips = chunk.unsqueeze(2).repeat(1, 1, 2, 1, 1)
            with self._autocast(future_rgb.device):
                tokens = model(clips).float()
                tokens = F.layer_norm(tokens, (tokens.shape[-1],))
                outputs.append(pool_patch_grid(tokens, self.config.consis_future_tokens_per_view))
        return torch.cat(outputs).reshape(batch, views, self.config.consis_future_tokens_per_view, -1)
