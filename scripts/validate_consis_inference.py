"""Check an actual Consis checkpoint against its LIBERO training contract."""

# ruff: noqa: SLF001

import dataclasses
import io
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main(checkpoint_dir: str, device: str = "cuda:0", dataset_dir: str | None = None):
    import jax
    import numpy as np
    from openpi_client import image_tools
    from PIL import Image
    import pyarrow.parquet as pq
    import torch

    from openpi.models.model import Observation
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from openpi.policies.policy_config import create_trained_policy
    from openpi.policies.policy_config import restore_consis_checkpoint_config
    from openpi.training.config import get_config
    from openpi.training.data_loader import transform_dataset

    torch.set_num_threads(4)
    config = restore_consis_checkpoint_config(get_config("pi05_libero_consis"), Path(checkpoint_dir))
    from openpi.shared.consis_paths import inference_paths
    from openpi.shared.consis_paths import normalization_asset_id

    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, **inference_paths(checkpoint_dir, config.model)),
        data=dataclasses.replace(
            config.data,
            assets=dataclasses.replace(
                config.data.assets,
                assets_dir=str(Path(checkpoint_dir) / "assets"),
                asset_id=normalization_asset_id(checkpoint_dir, config.data.assets.asset_id),
            ),
        ),
    )
    policy = create_trained_policy(config, checkpoint_dir, pytorch_device=device)
    model = policy._model
    source = Path(dataset_dir or (config.data.repo_ids[0] if config.data.repo_ids else config.data.repo_id))
    rows = pq.read_table(
        source / "data/chunk-000/episode_000000.parquet",
        columns=["image", "wrist_image", "state", "actions", "task_index"],
    ).to_pylist()
    tasks = {
        item["task_index"]: item["task"]
        for item in map(json.loads, (source / "meta/tasks.jsonl").read_text().splitlines())
    }
    step = 2
    count = config.model.consis_video_history_frames
    frames = {}
    for key, view in (("image", "base_0_rgb"), ("wrist_image", "left_wrist_0_rgb")):
        rgb = [np.asarray(Image.open(io.BytesIO(row[key]["bytes"])).convert("RGB")) for row in rows]
        indices = list(range(max(0, step - count + 1), step + 1))
        indices += [step] * (count - len(indices))
        frames[view] = np.stack([rgb[i] for i in indices])
    current = {view: window[min(step, count - 1)] for view, window in frames.items()}
    element = {
        "observation/image": image_tools.resize_with_pad(current["base_0_rgb"], 224, 224),
        "observation/wrist_image": image_tools.resize_with_pad(current["left_wrist_0_rgb"], 224, 224),
        "observation/video_history": frames["base_0_rgb"],
        "observation/wrist_video_history": frames["left_wrist_0_rgb"],
        "observation/state": np.asarray(rows[step]["state"], dtype=np.float32),
        "prompt": tasks[rows[step]["task_index"]],
    }
    dataset_history = {view: window.transpose(0, 3, 1, 2).astype(np.float32) / 255 for view, window in frames.items()}
    train_record = {
        "image": current["base_0_rgb"].transpose(2, 0, 1).astype(np.float32) / 255,
        "wrist_image": current["left_wrist_0_rgb"].transpose(2, 0, 1).astype(np.float32) / 255,
        "state": element["observation/state"],
        "actions": np.asarray(
            [row["actions"] for row in rows[step : step + config.model.action_horizon]], dtype=np.float32
        ),
        "prompt": element["prompt"],
        "video_history": dataset_history,
        "future_valid": np.array(1, dtype=bool),
        "future_images": {
            view: window[-1].transpose(2, 0, 1).astype(np.float32) / 255 for view, window in frames.items()
        },
    }
    data_config = config.data.create(config.assets_dirs, config.model)
    # Use the checkpoint stats for both sides, including custom asset IDs.
    from openpi.training.checkpoints import load_norm_stats

    data_config = dataclasses.replace(
        data_config, norm_stats=load_norm_stats(Path(checkpoint_dir) / "assets", data_config.asset_id)
    )
    training_inputs = transform_dataset([train_record], data_config)[0]
    inference_inputs = policy._input_transform(element)
    for key in ("state", "image", "image_mask", "tokenized_prompt", "tokenized_prompt_mask", "video_history"):
        jax.tree.map(np.testing.assert_array_equal, training_inputs[key], inference_inputs[key])
    print("Training/client image pixels, history, normalized state and prompt tokens match exactly.", flush=True)
    tensors = jax.tree.map(lambda value: torch.from_numpy(np.array(value)).to(device)[None], inference_inputs)
    observation = Observation.from_dict(tensors)
    # Encoder construction initializes modules and consumes RNG before loading weights.
    model._teachers._get_video(torch.device(device))
    with torch.no_grad():
        history = torch.stack([observation.video_history[view] for view in ("base_0_rgb", "left_wrist_0_rgb")], dim=1)
        torch.manual_seed(17)
        train_slots, train_masks = model._teachers.encode_object_history(history)
        torch.manual_seed(17)
        eval_slots, eval_masks = model._teachers.encode_object_history(history)
        torch.testing.assert_close(train_slots, eval_slots, rtol=0, atol=0)
        torch.testing.assert_close(train_masks, eval_masks, rtol=0, atol=0)
        prefix, pad, _, processed = model._build_object_guided_history_prefix(observation)
        noise = torch.randn(1, config.model.action_horizon, config.model.action_dim, device=device)
        time = torch.full((1,), 0.4, device=device)
        suffix, suffix_pad, suffix_att, cond = model.embed_suffix(processed.state, noise, time)
        suffix = suffix.to(prefix.dtype)
        _, _, joint = model._predict_dual_space_changes_and_actions(
            prefix, pad, suffix, suffix_pad, suffix_att, time, cond
        )
        joint_velocity = model.action_out_proj(joint[:, -config.model.action_horizon :].float())
        mask = model._prepare_attention_masks_4d(make_att_2d_masks(pad, torch.zeros_like(pad)), dtype=prefix.dtype)
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=mask,
            position_ids=pad.cumsum(dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )
        cached_velocity = model.denoise_step(processed.state, pad, cache, noise, time)
        error = float((joint_velocity - cached_velocity).abs().max())
        torch.testing.assert_close(joint_velocity, cached_velocity, atol=0.02, rtol=0.02)
    result = policy.infer(
        element, noise=np.zeros((config.model.action_horizon, config.model.action_dim), dtype=np.float32)
    )
    assert result["actions"].shape == (config.model.action_horizon, 7)
    assert np.isfinite(result["actions"]).all()
    assert set(model._teachers._models) == {"video"}
    print(
        json.dumps(
            {
                "checkpoint": checkpoint_dir,
                "siglip_tokens_per_view": config.model.consis_siglip_tokens_per_view,
                "video_tokens_per_view": config.model.consis_video_tokens_per_view,
                "history_frames": count,
                "action_rope_offset": 2 * config.model.consis_num_views * config.model.consis_future_tokens_per_view,
                "dtype": config.model.dtype,
                "joint_vs_cached_max_abs_error": error,
                "actions_shape": list(result["actions"].shape),
                "loaded_encoders": list(model._teachers._models),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
