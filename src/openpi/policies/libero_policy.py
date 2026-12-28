from __future__ import annotations

import dataclasses
import pathlib
from typing import TYPE_CHECKING

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

if TYPE_CHECKING:
    from openpi.models_pytorch.consis.video_latent import VideoLatentEncoder


def make_libero_example() -> dict:
    """Creates a random input example for the Libero policy."""
    return {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _parse_image_sequence(images) -> list[np.ndarray]:
    images = np.asarray(images)
    return [_parse_image(image) for image in images]


@dataclasses.dataclass
class ConsisVideoLatentInputs(transforms.DataTransformFn):
    """Attach online VideoSAUR latents for Consis inference."""

    video_encoder_cfg: str | None = None
    num_views: int = 2
    history_frames: int = 8
    device: str | None = None

    def __post_init__(self):
        self._encoder = None
        self._history = {}

    def reset(self) -> None:
        self._history.clear()

    def _should_reset(self, data: dict) -> bool:
        for key in ("reset_video_history", "reset_history", "episode_reset", "is_first"):
            if key in data and bool(np.asarray(data[key]).reshape(-1)[0]):
                return True
        for key in ("timestep", "step", "step_idx", "episode_step"):
            if key in data and int(np.asarray(data[key]).reshape(-1)[0]) == 0:
                return True
        return False

    def _default_config_path(self) -> str:
        return str(
            pathlib.Path(__file__).resolve().parents[1]
            / "models_pytorch"
            / "consis"
            / "vendor_videosaur"
            / "src"
            / "videosaur"
            / "configs"
            / "inference"
            / "clevrer_dinov2.yml"
        )

    def _get_encoder(self) -> VideoLatentEncoder:
        import torch

        from openpi.models_pytorch.consis.video_latent import VideoLatentEncoder

        if self._encoder is None:
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            cfg = pathlib.Path(self.video_encoder_cfg or self._default_config_path())
            if not cfg.is_absolute():
                cfg = pathlib.Path(__file__).resolve().parents[3] / cfg
            self._encoder = VideoLatentEncoder(str(cfg), device=device)
        return self._encoder

    def __call__(self, data: dict) -> dict:
        if self._should_reset(data):
            self.reset()
        if "actions" in data:
            return data

        if self.num_views == 1:
            latent_keys = ("video_latent",)
        elif self.num_views == 2:
            latent_keys = ("video_latent", "wrist_video_latent")
        elif self.num_views == 3:
            latent_keys = ("video_latent", "left_wrist_video_latent", "right_wrist_video_latent")
        else:
            raise ValueError(f"Consis supports 1, 2, or 3 views, got {self.num_views}.")
        if all(key in data for key in latent_keys):
            return data

        image_fields = [(latent_keys[0], ("observation/image",))]
        history_fields = [(latent_keys[0], ("observation/video_history", "observation/image_history"))]
        if self.num_views == 3:
            image_fields = [
                ("video_latent", ("observation/image",)),
                ("left_wrist_video_latent", ("observation/left_wrist_image", "observation/wrist_image")),
                ("right_wrist_video_latent", ("observation/right_wrist_image",)),
            ]
            history_fields = [
                ("video_latent", ("observation/video_history", "observation/image_history")),
                (
                    "left_wrist_video_latent",
                    ("observation/left_wrist_video_history", "observation/wrist_video_history"),
                ),
                ("right_wrist_video_latent", ("observation/right_wrist_video_history",)),
            ]
        elif self.num_views == 2:
            image_fields.append(("wrist_video_latent", ("observation/wrist_image", "observation/left_wrist_image")))
            history_fields.append(
                ("wrist_video_latent", ("observation/wrist_video_history", "observation/left_wrist_video_history"))
            )

        encoder = self._get_encoder()
        num_frames = int(getattr(encoder, "num_frames", self.history_frames))
        for view_idx, ((latent_key, image_keys), (_, history_keys)) in enumerate(
            zip(image_fields[: self.num_views], history_fields[: self.num_views], strict=True)
        ):
            if latent_key in data:
                continue
            history_key = next((key for key in history_keys if key in data), None)
            if history_key is not None:
                frames = _parse_image_sequence(data[history_key])
                latent = encoder.encode_frames(frames)
                data[latent_key] = latent.squeeze(0).detach().cpu().float().numpy()
                continue
            image_key = next((key for key in image_keys if key in data), None)
            if image_key not in data:
                raise ValueError(
                    f"Consis inference needs one of {image_keys}, one of {history_keys}, or precomputed `{latent_key}`."
                )
            if view_idx not in self._history:
                from openpi.models_pytorch.consis.video_latent import VideoHistoryBuffer

                self._history[view_idx] = VideoHistoryBuffer(num_frames=num_frames)
            self._history[view_idx].append(_parse_image(data[image_key]))
            latent = encoder.encode_frames(self._history[view_idx].as_list())
            data[latent_key] = latent.squeeze(0).detach().cpu().float().numpy()
        return data


@dataclasses.dataclass(frozen=True)
class LiberoInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType
    use_consis: bool = False
    num_views: int = 2

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        # Pi0 models support three image inputs at the moment: one third-person view,
        # and two wrist views (left and right). If your dataset does not have a particular type
        # of image, e.g. wrist images, you can comment it out here and replace it with zeros like we do for the
        # right wrist image below.
        base_image = _parse_image(data["observation/image"])
        if self.num_views == 3:
            left_wrist_key = "observation/left_wrist_image"
            if left_wrist_key not in data:
                left_wrist_key = "observation/wrist_image"
            left_wrist_image = _parse_image(data[left_wrist_key])
            right_wrist_image = _parse_image(data["observation/right_wrist_image"])
            right_wrist_mask = np.True_
        else:
            left_wrist_image = _parse_image(data["observation/wrist_image"])
            right_wrist_image = np.zeros_like(base_image)
            right_wrist_mask = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "right_wrist_0_rgb": right_wrist_mask,
            },
        }

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        if self.use_consis:
            if self.num_views == 3:
                video_keys = ("video_latent", "left_wrist_video_latent", "right_wrist_video_latent")
                target_keys = (
                    "future_vjepa",
                    "future_left_wrist_vjepa",
                    "future_right_wrist_vjepa",
                    "current_depth",
                    "current_left_wrist_depth",
                    "current_right_wrist_depth",
                    "compute_future_loss",
                )
            elif self.num_views == 2:
                video_keys = ("video_latent", "wrist_video_latent")
                target_keys = (
                    "future_vjepa",
                    "future_wrist_vjepa",
                    "current_depth",
                    "current_wrist_depth",
                    "compute_future_loss",
                )
            else:
                video_keys = ("video_latent",)
                target_keys = ("future_vjepa", "current_depth", "compute_future_loss")
            consis_keys = video_keys + (target_keys if "actions" in data else ())
            missing_keys = [key for key in consis_keys if key not in data]
            if missing_keys:
                raise ValueError(f"Missing ConsisVLA fields in LIBERO data: {missing_keys}")
            for key in consis_keys:
                inputs[key] = data[key]

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        # For Libero, we only return the first 7 actions (since the rest is padding).
        # For your own dataset, replace `7` with the action dimension of your dataset.
        return {"actions": np.asarray(data["actions"][..., :7])}
