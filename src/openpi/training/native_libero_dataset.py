"""Episode-local RGB windows for online teachers. No encoder runs in workers."""

import numpy as np
import torch

IMAGE_KEYS = ("image", "wrist_image")


def image_delta_timestamps(fps, history_frames, future_offset, *, image_keys=IMAGE_KEYS):
    offsets = [*range(1 - history_frames, 1), future_offset]
    return {key: [offset / fps for offset in offsets] for key in image_keys}


def split_image_window(frames, padding, history_frames):
    """Use right-padding at episode starts, matching VideoHistoryBuffer."""
    frames = np.asarray(frames)
    padding = np.asarray(padding, dtype=bool)
    if len(frames) != history_frames + 1 or len(padding) != len(frames):
        raise ValueError("Expected history_frames + one future image and matching padding flags.")
    valid_history = frames[:history_frames][~padding[:history_frames]]
    if len(valid_history) == 0:
        raise ValueError("The current frame must be valid.")
    history = np.concatenate(
        [valid_history, np.repeat(valid_history[-1:], history_frames - len(valid_history), axis=0)], axis=0
    )
    return frames[history_frames - 1], history, frames[-1]


class NativeLiberoWindows(torch.utils.data.Dataset):
    def __init__(self, dataset, history_frames, *, image_keys=IMAGE_KEYS, view_keys=("base_0_rgb", "left_wrist_0_rgb")):
        self.dataset = dataset
        self.history_frames = history_frames
        if len(image_keys) != len(view_keys):
            raise ValueError("Each image column needs one model view key.")
        self.image_keys = tuple(image_keys)
        self.view_keys = tuple(view_keys)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        history, future = {}, {}
        future_valid = True
        for key, view in zip(self.image_keys, self.view_keys, strict=True):
            future_valid = future_valid and not bool(item[f"{key}_is_pad"][-1])
            current, clip, target = split_image_window(item[key], item[f"{key}_is_pad"], self.history_frames)
            item[key] = current
            history[view] = clip
            future[view] = target
        item["video_history"] = history
        item["future_images"] = future
        item["future_valid"] = np.asarray(future_valid, dtype=bool)
        return item
