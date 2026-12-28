"""Native LIBERO transforms for online Consis training and deployment."""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.policies import libero_policy


def simulator_actions(actions, *, one_is_open=True):
    actions = np.asarray(actions).copy()
    if not np.isfinite(actions).all() or np.any((actions[..., -1] < 0) | (actions[..., -1] > 1)):
        raise ValueError("Native dataset gripper actions must be finite and in [0,1].")
    actions[..., -1] = 1.0 - 2.0 * actions[..., -1] if one_is_open else 2.0 * actions[..., -1] - 1.0
    return actions


@dataclasses.dataclass(frozen=True)
class ConsisVideoHistoryInputs(transforms.DataTransformFn):
    """Keep per-step RGB windows for the model's shared online VideoSAUR path."""

    history_frames: int = 8

    def __call__(self, data):
        if "actions" in data:
            return data  # Dataset windows are already episode-local float CHW RGB.
        data = dict(data)
        history = {}
        for key, view in (
            ("observation/video_history", "base_0_rgb"),
            ("observation/wrist_video_history", "left_wrist_0_rgb"),
        ):
            if key not in data:
                raise ValueError(f"Consis inference requires `{key}` collected at every environment step.")
            frames = np.asarray(data[key])
            if frames.ndim != 4 or len(frames) == 0:
                raise ValueError(f"Expected nonempty THWC or TCHW RGB history for `{key}`.")
            if frames.shape[-1] == 3:
                frames = frames.transpose(0, 3, 1, 2)
            elif frames.shape[1] != 3:
                raise ValueError(f"Expected three RGB channels for `{key}`.")
            frames = frames.astype(np.float32) / 255.0 if frames.dtype == np.uint8 else frames.astype(np.float32)
            if not np.isfinite(frames).all() or np.any((frames < 0) | (frames > 1)):
                raise ValueError(f"History `{key}` must be uint8 RGB or float RGB in [0,1].")
            frames = frames[-self.history_frames :]
            if len(frames) < self.history_frames:
                frames = np.concatenate([frames, np.repeat(frames[-1:], self.history_frames - len(frames), axis=0)])
            history[view] = np.ascontiguousarray(frames)
        data["video_history"] = history
        # Always derive slots from the raw windows through the shared model path.
        data.pop("video_latent", None)
        data.pop("wrist_video_latent", None)
        return data


@dataclasses.dataclass(frozen=True)
class ConsisLiberoInputs(transforms.DataTransformFn):
    model_type: object
    # RLDS-style 1=open, 0=closed -> simulator -1=open, +1=closed.
    gripper_one_is_open: bool = True
    gripper_is_binary: bool = False

    def __call__(self, data):
        data = dict(data)
        if "actions" in data and self.gripper_is_binary:
            data["actions"] = simulator_actions(data["actions"], one_is_open=self.gripper_one_is_open)
        result = libero_policy.LiberoInputs(model_type=self.model_type)(data)
        for key in ("video_history", "future_images", "future_valid"):
            if key in data:
                result[key] = data[key]
        return result


@dataclasses.dataclass(frozen=True)
class ConsisRoboTwinInputs(transforms.DataTransformFn):
    """RoboTwin's three cameras and 14 joints, preserving pretrained Aloha conventions."""

    adapt_to_pi: bool = False
    window_size: int = 256

    def __call__(self, data):
        from openpi_client import image_tools

        from openpi.policies import aloha_policy

        result = aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)(dict(data))
        masks = {}
        for view, image in result["image"].items():
            height, width = image.shape[:2]
            ratio = max(height / 224, width / 224)
            resized_height, resized_width = int(height / ratio), int(width / ratio)
            top, left = (224 - resized_height) // 2, (224 - resized_width) // 2
            valid = np.zeros((224, 224), dtype=bool)
            valid[top : top + resized_height, left : left + resized_width] = True
            masks[view] = valid.reshape(16, 14, 16, 14).all(axis=(1, 3)).reshape(256)
        result["image_patch_masks"] = masks
        for key in ("video_history", "future_images"):
            if data.get(key) is None:
                continue
            result[key] = {}
            for view, window in data[key].items():
                frames = np.asarray(window)
                frames = np.moveaxis(frames, -3, -1)  # CHW/TCHW -> HWC/THWC
                frames = image_tools.convert_to_uint8(frames)
                frames = image_tools.resize_with_pad(frames, self.window_size, self.window_size)
                result[key][view] = np.moveaxis(frames, -1, -3).astype(np.float32) / 255.0
        if "future_valid" in data:
            result["future_valid"] = data["future_valid"]
        return result
