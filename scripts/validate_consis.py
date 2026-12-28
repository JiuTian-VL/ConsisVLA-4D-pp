"""Validate online Consis teachers, training gradients, and inference on a GPU."""

# ruff: noqa: SLF001

import dataclasses
import json
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main(device: str = "cuda:0", batch_size: int = 1):
    import jax
    import safetensors.torch
    import torch

    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.training.config import get_config
    from openpi.training.data_loader import create_data_loader

    config = dataclasses.replace(get_config("pi05_libero_consis"), batch_size=batch_size, num_workers=0)
    observation, actions = next(iter(create_data_loader(config, framework="pytorch", num_batches=1)))
    observation = jax.tree.map(lambda value: value.to(device), observation)
    actions = actions.to(device=device, dtype=torch.float32)
    model = PI0Pytorch(config.model).to(device)
    missing, unexpected = safetensors.torch.load_model(
        model, str(config.pytorch_weight_path) + "/model.safetensors", strict=False
    )
    extras = (
        "alignment.",
        "teacher_fusion.",
        "consis_vision.",
        "depth_expert.",
        "vjepa_expert.",
        "depth_predictors.",
        "vjepa_predictors.",
    )
    if any(not key.startswith(extras) for key in missing) or unexpected:
        raise ValueError(f"Base checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.initialize_change_experts_from_action_expert()
    model.gradient_checkpointing_enable()
    model.train()
    loss = model(observation, actions).mean()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss.")
    loss.backward()
    parameters = {
        "siglip": model.paligemma_with_expert.paligemma.vision_tower.vision_model.encoder.layers[
            0
        ].self_attn.q_proj.weight,
        "slot_projector": model.consis_vision.video_projector[0].weight,
        "depth": model.depth_predictors["main"].net[-1].weight,
        "vjepa": model.vjepa_predictors["main"].net[-1].weight,
    }
    for group in config.model.consis_alignment_groups:
        parameters[f"student_{group}"] = model.alignment[group].projector[0].weight
        parameters[f"gate_{group}"] = model.alignment[group].gate.weight
        parameters[f"teacher_mixture_{group}"] = model.teacher_fusion[group].scorer[-1].weight
    gradients = {
        name: float(value.grad.float().norm()) if value.grad is not None else 0 for name, value in parameters.items()
    }
    if any(value <= 0 for value in gradients.values()):
        raise ValueError(f"Missing gradients: {gradients}")
    for encoder in model._teachers._models.values():
        frozen = encoder.model if hasattr(encoder, "model") else encoder
        if frozen.training or any(p.requires_grad or p.grad is not None for p in frozen.parameters()):
            raise ValueError("Teacher is not frozen/eval.")
    metrics = {name: float(value) for name, value in model.last_loss_metrics.items()}
    model.zero_grad(set_to_none=True)
    model.eval()
    predicted = model.sample_actions(device, observation.replace(future_images=None, future_valid=None), num_steps=2)
    if predicted.shape != actions.shape or not torch.isfinite(predicted).all():
        raise ValueError("Invalid inference actions.")
    print(
        json.dumps(
            {
                "loss": float(loss.detach()),
                "metrics": metrics,
                "gradient_norms": gradients,
                "inference_shape": list(predicted.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
