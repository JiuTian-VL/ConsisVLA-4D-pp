"""Loss logging regressions: distributed means, resume rollback, and trainer integration."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from openpi.training import loss_logging


def test_distributed_interval_mean_is_detached_and_includes_other_ranks(monkeypatch):
    metrics = loss_logging.MeanMetrics("cpu")
    source = torch.tensor(2.0, requires_grad=True)
    metrics.update({"loss": source})
    metrics.update({"loss": source * 2})
    reductions = []

    def reduce_other_rank(values, op):
        reductions.append(values.clone())
        values.add_(torch.tensor([14.0, 2.0]))  # other rank logged losses 6 and 8

    monkeypatch.setattr(loss_logging.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(loss_logging.dist, "all_reduce", reduce_other_rank)
    assert metrics.average()["loss"] == 5
    assert metrics.total.grad_fn is None
    assert source.grad is None
    assert len(reductions) == 1
    # Logging does not modify the interval accumulator.
    assert metrics.average()["loss"] == 5
    metrics.clear()
    assert metrics.steps == 0


def test_resume_rolls_back_metrics_after_checkpoint_and_repairs_partial_tail(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = loss_logging.LocalMetricsLog(path)
    for step in (100, 200, 300):
        log.append(step, {"loss": 1 / step})
    with path.open("a") as output:
        output.write('{"step":400,"loss":')
    assert [row["step"] for row in loss_logging.read_metrics(path)] == [100, 200, 300]
    resumed = loss_logging.LocalMetricsLog(path, resume_step=200)
    resumed.append(250, {"loss": 0.2})
    assert [row["step"] for row in loss_logging.read_metrics(path)] == [100, 200, 250]
    with pytest.raises(FileExistsError, match="Metrics already exist"):
        loss_logging.LocalMetricsLog(path)
    with pytest.raises(ValueError, match="greater"):
        resumed.append(250, {"loss": 0.1})


def test_plot_supports_components_missing_values_and_short_history(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = loss_logging.LocalMetricsLog(path)
    log.append(1, {"loss": 2.0, "action_loss": 1.0, "depth_delta_loss": float("nan")})
    log.append(2, {"loss": 1.0, "action_loss": 0.5, "alignment_middle_loss": 0.25})
    assert json.loads(path.read_text().splitlines()[0])["depth_delta_loss"] is None
    figure_path = loss_logging.plot_loss_curves(tmp_path, smooth=20)
    with Image.open(figure_path) as figure:
        assert figure.format == "PNG"
        assert figure.width > 100
        assert figure.height > 100
    assert loss_logging.read_metrics(path)[-1]["loss"] == 1.0


def test_real_training_loop_logs_completed_steps_and_final_partial_interval(monkeypatch, tmp_path):
    from openpi.training.config import get_config
    from scripts import train_pytorch

    class TinyModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))
            self.last_loss_metrics = {}

        def forward(self, observation, actions):
            loss = (self.weight - actions).square()
            self.last_loss_metrics = {"action_loss": loss.detach().mean()}
            return loss

    config = get_config("debug_pi05")
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model),
        exp_name="loss_logging_test",
        checkpoint_base_dir=str(tmp_path),
        pytorch_training_precision="float32",
        pytorch_weight_path=None,
        wandb_enabled=False,
        num_train_steps=3,
        log_interval=2,
        overwrite=False,
    )
    monkeypatch.setattr(train_pytorch, "setup_ddp", lambda: (False, 0, torch.device("cpu")))
    monkeypatch.setattr(train_pytorch, "init_wandb", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        train_pytorch, "build_datasets", lambda config: ([(torch.zeros(1, 1), torch.zeros(1, 1))], SimpleNamespace())
    )
    monkeypatch.setattr(train_pytorch.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", TinyModel)
    monkeypatch.setattr(train_pytorch, "save_checkpoint", lambda *args: None)
    train_pytorch.train_loop(config)
    records = loss_logging.read_metrics(config.checkpoint_dir)
    assert [row["step"] for row in records] == [2, 3]
    assert [row["interval_steps"] for row in records] == [2, 1]
    assert all(row["world_size"] == 1 for row in records)
    assert all(row["time_per_step"] > 0 for row in records)
    np.testing.assert_allclose([row["loss"] for row in records], [row["action_loss"] for row in records])
    assert (config.checkpoint_dir / "loss_curves.png").is_file()
