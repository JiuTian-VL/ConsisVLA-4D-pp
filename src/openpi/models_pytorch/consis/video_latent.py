"""Online VideoSAUR latent helpers for ConsisVLA+ inference."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2 as transforms


class VideoHistoryBuffer:
    """Rolling per-camera frame buffer that yields a fixed-length video window."""

    def __init__(self, num_frames: int = 8) -> None:
        self.num_frames = int(num_frames)
        self._frames: deque[Image.Image] = deque(maxlen=self.num_frames)

    def append(self, frame) -> None:
        if isinstance(frame, Image.Image):
            img = frame.convert("RGB")
        else:
            img = Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB")
        self._frames.append(img)

    def as_list(self) -> list[Image.Image]:
        if not self._frames:
            raise ValueError("VideoHistoryBuffer is empty.")
        frames = list(self._frames)
        if len(frames) < self.num_frames:
            frames = frames + [frames[-1]] * (self.num_frames - len(frames))
        return frames[-self.num_frames :]


class VideoLatentEncoder:
    """Thin VideoSAUR inference wrapper matching ConsisVLA+ `get_video_latent`."""

    def __init__(
        self,
        config_path: str | None = None,
        device: str | torch.device = "cuda",
        *,
        num_frames: int | None = None,
        checkpoint_path: str | None = None,
        dinov2_path: str | None = None,
    ) -> None:
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.dinov2_path = dinov2_path
        self.device = torch.device(device)
        self.model = None
        self.input_size = 196
        self.num_frames = 8
        self._frame_transform = self._build_frame_transform()
        if config_path:
            self.model = self._load_model(config_path)
        # The policy/checkpoint history length overrides inference-YAML defaults.
        if num_frames is not None:
            self.num_frames = int(num_frames)
        if self.num_frames < 1:
            raise ValueError("Video history length must be positive.")

    def _load_model(self, config_path: str):
        import sys

        from omegaconf import OmegaConf

        from openpi.shared.consis_paths import video_config_path

        config_path = Path(video_config_path(config_path))
        vendor_root = Path(__file__).resolve().parent / "vendor_videosaur" / "src"
        if (vendor_root / "videosaur" / "videosaur").is_dir():
            sys.path.insert(0, str(vendor_root))
        else:
            raise FileNotFoundError(f"Vendored VideoSAUR package not found at {vendor_root}")

        from videosaur.videosaur import configuration
        from videosaur.videosaur import models

        infer_cfg = OmegaConf.load(str(config_path))
        input_cfg = infer_cfg.get("input", {})
        transform_cfg = input_cfg.get("transforms", {}) if input_cfg is not None else {}
        self.input_size = int(transform_cfg.get("input_size", self.input_size))
        self.num_frames = int(infer_cfg.get("num_frames", self.num_frames))
        self._frame_transform = self._build_frame_transform()
        model_config_path = self._resolve_path(infer_cfg.model_config, config_path.parent)
        checkpoint_path = self.checkpoint_path or infer_cfg.get("checkpoint") or os.environ.get("CONSIS_VIDEOSAUR_CKPT")
        if not checkpoint_path:
            raise FileNotFoundError(
                "VideoSAUR checkpoint is not set. Put `checkpoint` in the inference cfg or set "
                "CONSIS_VIDEOSAUR_CKPT=/path/to/video_encoder.ckpt."
            )
        checkpoint_path = self._resolve_path(checkpoint_path, config_path.parent)
        conf = configuration.load_config(str(model_config_path))
        if self.dinov2_path:
            conf.model.encoder["hf_model_name"] = self.dinov2_path
        model = models.build(conf.model, conf.optimizer)
        ckpt = torch.load(str(checkpoint_path), map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        model = model.eval().to(self.device)
        if hasattr(model, "initializer"):
            model.initializer.n_slots = infer_cfg.n_slots
        return model

    def _build_frame_transform(self):
        return transforms.Compose(
            [
                transforms.ToImage(),
                transforms.Resize((self.input_size, self.input_size)),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    @staticmethod
    def _resolve_path(value: str | os.PathLike, base_dir: Path) -> Path:
        path = Path(os.path.expandvars(os.path.expanduser(str(value))))
        if not path.is_absolute():
            path = base_dir / path
        return path.resolve()

    def encode_tensor(self, video: torch.Tensor, *, return_masks: bool = False):
        if self.model is None:
            raise RuntimeError("VideoLatentEncoder was constructed without a config_path.")
        video = video.to(self.device)
        with torch.inference_mode():
            encoder_out = self.model.encoder(video)
            features = encoder_out["features"]
            slots_init = self.model.initializer(batch_size=features.shape[0]).to(self.device)
            out = self.model.processor(slots_init, features)
            slots = out["state"]
            if torch.isnan(slots).any():
                slots = torch.nan_to_num(slots, nan=1.0)
            slots = slots.to(torch.bfloat16)
            if return_masks:
                masks = out["corrector"]["masks"][:, -1].float()
                side = int(masks.shape[-1] ** 0.5)
                if side * side != masks.shape[-1]:
                    raise ValueError("VideoSAUR masks must have a square patch grid.")
                return slots, masks.reshape(*masks.shape[:-1], side, side)
            return slots

    def encode_frames(self, frames: Iterable[Image.Image]) -> torch.Tensor:
        tensors = []
        for frame in frames:
            if isinstance(frame, Image.Image):
                arr = np.asarray(frame.convert("RGB"))
            else:
                arr = np.asarray(frame)
                if np.issubdtype(arr.dtype, np.floating):
                    arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                elif arr.dtype != np.uint8:
                    arr = arr.astype(np.uint8)
            tensors.append(self._frame_transform(arr))
        while len(tensors) < self.num_frames:
            tensors.append(tensors[-1].clone())
        tensors = tensors[-self.num_frames :]
        video = torch.stack(tensors, dim=0).unsqueeze(0)
        return self.encode_tensor(video)
