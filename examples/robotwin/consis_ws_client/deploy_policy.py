"""Three-camera RoboTwin client with per-executed-action Consis history."""

from collections import deque
import logging
from pathlib import Path

import numpy as np
from openpi_client import image_tools

CAMERAS = (
    ("head_camera", "cam_high", "base_0_rgb"),
    ("left_camera", "cam_left_wrist", "left_wrist_0_rgb"),
    ("right_camera", "cam_right_wrist", "right_wrist_0_rgb"),
)
logger = logging.getLogger(__name__)


def encode_obs(observation):
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite RoboTwin joint state [14], got {state.shape}")
    images = {}
    for camera, image_key, _ in CAMERAS:
        rgb = np.asarray(observation["observation"][camera]["rgb"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 HWC RGB for {camera}, got {rgb.shape}/{rgb.dtype}")
        images[image_key] = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return {"state": state.copy(), "images": images}


class ConsisRoboTwinModel:
    def __init__(self, usr_args, *, client=None):
        if client is None:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            client = WebsocketClientPolicy(usr_args.get("host", "127.0.0.1"), int(usr_args.get("port", 58686)))
        self.policy = client
        self.metadata = client.get_server_metadata()
        if not self.metadata.get("consis_model") or self.metadata.get("num_views") != 3:
            raise ValueError(f"Expected a three-camera Consis server, got {self.metadata}")
        expected = usr_args.get("checkpoint_dir")
        if expected and Path(self.metadata.get("checkpoint_dir", "")).resolve() != Path(expected).resolve():
            raise ValueError(f"Server checkpoint differs from the requested checkpoint: {self.metadata}")
        self.history_frames = int(self.metadata["video_history_frames"])
        self.action_horizon = int(self.metadata["action_horizon"])
        self.replan_steps = int(usr_args.get("replan_steps", self.action_horizon))
        if self.history_frames < 1 or not 1 <= self.replan_steps <= self.action_horizon:
            raise ValueError("Invalid history length or replan_steps for this checkpoint")
        self.history = {view: deque(maxlen=self.history_frames) for _, _, view in CAMERAS}
        self.latest = None
        self.inference_count = 0
        self.executed_steps = 0
        logger.info(
            "Consis RoboTwin: checkpoint=%s, history=%s, horizon=%s, replan=%s",
            self.metadata["checkpoint_dir"],
            self.history_frames,
            self.action_horizon,
            self.replan_steps,
        )

    def reset_model(self):
        for history in self.history.values():
            history.clear()
        self.latest = None
        self.inference_count = 0
        self.executed_steps = 0

    def observe(self, observation):
        self.latest = encode_obs(observation)
        for _, image_key, view in CAMERAS:
            # Same PIL letterbox as ConsisRoboTwinInputs; reduce websocket payloads.
            rgb = self.latest["images"][image_key].transpose(1, 2, 0)
            rgb = image_tools.resize_with_pad(rgb, 256, 256)
            self.history[view].append(np.ascontiguousarray(rgb.transpose(2, 0, 1)))

    def get_action(self, instruction):
        if self.latest is None or not instruction:
            raise ValueError("A current observation and task instruction are required")
        windows = {}
        for view, history in self.history.items():
            frames = list(history)
            frames += [frames[-1]] * (self.history_frames - len(frames))
            windows[view] = np.stack(frames)
        policy_input = {**self.latest, "prompt": str(instruction), "video_history": windows}
        actions = np.asarray(self.policy.infer(policy_input)["actions"], dtype=np.float32)
        if actions.shape != (self.action_horizon, 14) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite absolute qpos actions [{self.action_horizon},14], got {actions.shape}")
        self.inference_count += 1
        return actions[: self.replan_steps]


def get_model(usr_args):
    return ConsisRoboTwinModel(usr_args)


def eval(task_env, model, observation):
    if model.latest is None:
        model.observe(observation)
    actions = model.get_action(task_env.get_instruction())
    for action in actions:
        previous = task_env.take_action_cnt
        task_env.take_action(action, action_type="qpos")
        if task_env.take_action_cnt == previous:
            break
        model.executed_steps += 1
        # Include every executed action, not only action-chunk boundaries.
        model.observe(task_env.get_obs())
        if task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim:
            break


def reset_model(model):
    model.reset_model()
