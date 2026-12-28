import dataclasses
import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def restore_consis_checkpoint_config(train_config: _config.TrainConfig, checkpoint_dir: pathlib.Path):
    """Restore the exact online Consis architecture, precision, and dataset conventions."""
    from openpi.shared.consis_paths import read_checkpoint_metadata

    saved = read_checkpoint_metadata(checkpoint_dir)["config"]
    model_values = saved["model"]
    if not model_values.get("use_consis") or model_values.get("consis_version") != 2:
        raise ValueError("Checkpoint does not describe the current Consis architecture.")
    model_fields = {field.name for field in dataclasses.fields(train_config.model)}
    model_updates = {key: value for key, value in model_values.items() if key in model_fields}
    model_updates["consis_alignment_groups"] = tuple(model_values["consis_alignment_groups"])
    model_updates["dtype"] = saved.get("pytorch_training_precision", model_values["dtype"])
    model = dataclasses.replace(train_config.model, **model_updates)
    data_values = saved["data"]
    data_updates = {
        key: data_values[key]
        for key in (
            "repo_id",
            "repo_ids",
            "gripper_one_is_open",
            "gripper_is_binary",
            "adapt_to_pi",
            "use_delta_joint_actions",
        )
        if key in data_values
    }
    data_updates["assets"] = dataclasses.replace(train_config.data.assets, asset_id=data_values["assets"]["asset_id"])
    data_updates["base_config"] = dataclasses.replace(
        train_config.data.base_config or _config.DataConfig(),
        use_quantile_norm=data_values.get("base_config", {}).get("use_quantile_norm", False),
    )
    return dataclasses.replace(train_config, model=model, data=dataclasses.replace(train_config.data, **data_updates))


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    consis = bool(getattr(train_config.model, "use_consis", False))
    if consis:
        train_config = restore_consis_checkpoint_config(train_config, pathlib.Path(checkpoint_dir))
        from openpi.shared.consis_paths import inference_paths
        from openpi.shared.consis_paths import normalization_asset_id

        train_config = dataclasses.replace(
            train_config,
            model=dataclasses.replace(train_config.model, **inference_paths(checkpoint_dir, train_config.model)),
        )
        # Inference must use checkpoint statistics without accessing the training dataset/assets.
        train_config = dataclasses.replace(
            train_config,
            data=dataclasses.replace(
                train_config.data,
                assets=dataclasses.replace(
                    train_config.data.assets,
                    assets_dir=str(pathlib.Path(checkpoint_dir) / "assets"),
                    asset_id=normalization_asset_id(checkpoint_dir, train_config.data.assets.asset_id),
                ),
            ),
        )
        if norm_stats is not None:
            raise ValueError("Consis evaluation uses normalization statistics saved in the training checkpoint.")

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params(train_config.model.dtype if consis else "bfloat16")
    else:
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
    output_norm_stats = {}
    if "actions" in norm_stats:
        output_norm_stats["actions"] = norm_stats["actions"]
    elif "action" in norm_stats:
        output_norm_stats["actions"] = norm_stats["action"]
    if getattr(train_config.data, "use_delta_joint_actions", False) and "state" in norm_stats:
        # AbsoluteActions adds the current joints back after action unnormalization.
        output_norm_stats["state"] = norm_stats["state"]

    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    metadata = dict(train_config.policy_metadata or {})
    if consis:
        metadata.update(
            consis_model=True,
            video_history_frames=train_config.model.consis_video_history_frames,
            requires_per_step_video_history=True,
            siglip_tokens_per_view=train_config.model.consis_siglip_tokens_per_view,
            video_tokens_per_view=train_config.model.consis_video_tokens_per_view,
            num_views=train_config.model.consis_num_views,
            image_keys=list(train_config.model.consis_image_keys),
            action_horizon=train_config.model.action_horizon,
            checkpoint_dir=str(pathlib.Path(checkpoint_dir).resolve()),
        )
    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(output_norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
