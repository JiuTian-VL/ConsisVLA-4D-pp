"""Local, resumable training metrics and headless loss plots."""

import json
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist


class MeanMetrics:
    """Accumulate detached scalars on-device; communicate only at log boundaries."""

    def __init__(self, device):
        self.device = device
        self.clear()

    def clear(self):
        self.names = ()
        self.total = None
        self.steps = 0

    @torch.no_grad()
    def update(self, metrics):
        names = tuple(sorted(metrics))
        if self.steps and names != self.names:
            raise ValueError("Metric names changed inside a logging interval.")
        self.names = names
        values = torch.stack(
            [torch.as_tensor(metrics[name], device=self.device).detach().float().reshape(()) for name in names]
        )
        if self.total is None:
            self.total = values
        else:
            self.total.add_(values)
        self.steps += 1

    def average(self):
        if not self.steps:
            raise ValueError("No training metrics have been accumulated.")
        values = torch.cat([self.total, self.total.new_tensor([self.steps])])
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
        return dict(zip(self.names, (values[:-1] / values[-1]).cpu().tolist(), strict=True))


def read_metrics(path):
    """Read complete JSONL records, tolerating an interrupted final write."""
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            if index == len(lines) - 1 and not line.endswith("\n"):
                break
            raise ValueError(f"Invalid metrics record at {path}:{index + 1}") from error
        if not isinstance(record, dict) or not isinstance(record.get("step"), int):
            raise ValueError(f"Missing integer step at {path}:{index + 1}")
        records.append(record)
    return records


class LocalMetricsLog:
    """Rank-zero writer. On resume, discard records beyond the restored step."""

    def __init__(self, path, *, resume_step=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.last_step = None
        if self.path.exists() and self.path.stat().st_size:
            if resume_step is None:
                raise FileExistsError(f"Metrics already exist at {self.path}; use --resume or a new experiment name.")
            records = [record for record in read_metrics(self.path) if record["step"] <= resume_step]
            temporary = self.path.with_suffix(".jsonl.tmp")
            temporary.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            temporary.replace(self.path)
            if records:
                self.last_step = records[-1]["step"]
        self.path.touch(exist_ok=True)

    def append(self, step, metrics):
        if self.last_step is not None and step <= self.last_step:
            raise ValueError(f"Metric step {step} must be greater than {self.last_step}.")
        # Preserve a readable record even when training produces NaN/Inf.
        values = {name: value if math.isfinite(value) else None for name, value in metrics.items()}
        record = {**values, "step": step, "timestamp": time.time()}
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, allow_nan=False) + "\n")
        self.last_step = step


def plot_loss_curves(path, *, output=None, smooth=20):
    """Plot thin gray interval means and a teal EMA on compact white-grid axes."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if smooth < 1:
        raise ValueError("EMA span must be positive.")
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.jsonl"
    records = read_metrics(path)
    names = sorted({name for record in records for name in record if name == "loss" or name.endswith("_loss")})
    if not names:
        raise ValueError(f"No loss metrics in {path}.")
    if "loss" in names:
        names.remove("loss")
        names.insert(0, "loss")
    columns = min(2, len(names))
    figure, axes = plt.subplots(
        math.ceil(len(names) / columns),
        columns,
        squeeze=False,
        figsize=(4.6 * columns, 3.3 * math.ceil(len(names) / columns)),
        facecolor="white",
    )
    try:
        for axis, name in zip(axes.flat, names, strict=False):
            points = [
                (record["step"], record.get(name))
                for record in records
                if isinstance(record.get(name), int | float) and math.isfinite(record[name])
            ]
            if points:
                steps, values = map(np.asarray, zip(*points, strict=True))
                axis.plot(
                    steps,
                    values,
                    color="#b8bec3",
                    linewidth=0.45,
                    alpha=0.8,
                    label="raw (per-interval mean)",
                    zorder=2,
                )
                if smooth > 1:
                    alpha = 2.0 / (smooth + 1)
                    smoothed = np.empty(len(values), dtype=float)
                    smoothed[0] = values[0]
                    for index in range(1, len(values)):
                        smoothed[index] = alpha * values[index] + (1 - alpha) * smoothed[index - 1]
                    axis.plot(steps, smoothed, color="#168779", linewidth=0.9, label=f"EMA {smooth}", zorder=3)
                axis.legend(
                    loc="upper right",
                    frameon=False,
                    fontsize=7,
                    handlelength=2.2,
                    handletextpad=0.6,
                    labelspacing=0.25,
                    borderaxespad=0.6,
                )
            axis.set_facecolor("white")
            axis.set(title=name, xlabel="Optimizer step", ylabel="Loss")
            axis.title.set_fontsize(10)
            axis.xaxis.label.set_size(8)
            axis.yaxis.label.set_size(8)
            axis.tick_params(labelsize=7, width=0.5, length=3, color="#333333")
            axis.grid(color="#d8d8d8", linewidth=0.5, alpha=0.85, zorder=0)
            axis.set_axisbelow(True)
            axis.margins(x=0.02, y=0.05)
            for spine in axis.spines.values():
                spine.set_color("#333333")
                spine.set_linewidth(0.6)
        for axis in list(axes.flat)[len(names) :]:
            axis.set_visible(False)
        figure.tight_layout(pad=1.2, h_pad=2.0, w_pad=1.6)
        destination = Path(output) if output is not None else path.with_name("loss_curves.png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=200, facecolor="white")
    finally:
        plt.close(figure)
    return destination


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plot logged training losses with interval means and EMA.")
    parser.add_argument("path", help="metrics.jsonl or its checkpoint experiment directory")
    parser.add_argument("--output", default=None)
    parser.add_argument("--smooth", type=int, default=20)
    args = parser.parse_args()
    print(plot_loss_curves(args.path, output=args.output, smooth=args.smooth))
