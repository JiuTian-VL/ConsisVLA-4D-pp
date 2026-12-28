"""Run fixed-seed LIBERO inference and optionally compare a saved output baseline."""

# ruff: noqa: SLF001

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--observation", type=Path, help="NPZ of raw policy input fields; no pickle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--atol", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    policy = create_trained_policy(get_config("pi05_libero_consis"), args.checkpoint, pytorch_device=args.device)
    model = policy._model
    if args.observation:
        with np.load(args.observation, allow_pickle=False) as archive:
            observation = {key: archive[key] for key in archive.files}
        observation["prompt"] = str(observation["prompt"].item())
    else:
        rng = np.random.default_rng(args.seed)
        history = model.config.consis_video_history_frames
        main_rgb = rng.integers(0, 256, (history, 256, 256, 3), dtype=np.uint8)
        wrist = rng.integers(0, 256, main_rgb.shape, dtype=np.uint8)
        observation = {
            "observation/image": main_rgb[-1],
            "observation/wrist_image": wrist[-1],
            "observation/video_history": main_rgb,
            "observation/wrist_video_history": wrist,
            "observation/state": np.array([0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 0.02, 0.02], dtype=np.float32),
            "prompt": "pick up the black bowl and place it on the plate",
        }
    # Initialize the frozen encoder before seeding its stochastic slot initializer.
    model._teachers._get_video(torch.device(args.device))
    values = {}

    def capture(_module, inputs, outputs):
        values["slots"] = inputs[1].detach().float().cpu().numpy()
        values["masks"] = inputs[2].detach().float().cpu().numpy()
        values["selected_indices"] = outputs[2].detach().cpu().numpy()
        values["fused_tokens"] = outputs[1].detach().float().cpu().numpy()

    hook = model.consis_vision.register_forward_hook(capture)
    try:
        torch.manual_seed(args.seed)
        noise = np.zeros((model.config.action_horizon, model.config.action_dim), dtype=np.float32)
        values["actions"] = policy.infer(observation, noise=noise)["actions"]
    finally:
        hook.remove()
    assert values["actions"].shape == (model.config.action_horizon, 7)
    assert all(np.isfinite(value).all() for value in values.values())
    assert set(model._teachers._models) == {"video"}
    comparison = {}
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as reference:
            for name, value in values.items():
                np.testing.assert_allclose(value, reference[name], rtol=0.0, atol=args.atol, err_msg=name)
                comparison[name] = float(np.max(np.abs(value.astype(float) - reference[name].astype(float))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **values)
    print(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "actions_shape": list(values["actions"].shape),
                "loaded_teachers": list(model._teachers._models),
                "reference_max_abs_error": comparison,
                "output": str(args.output),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
