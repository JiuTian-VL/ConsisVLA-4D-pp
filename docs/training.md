# Training

## LIBERO data

The v2 pipeline reads raw RGB from a local LeRobot image dataset. It requires
`meta/info.json`, `meta/tasks.jsonl`, episode metadata and Parquet files with:

| Column | Meaning |
|---|---|
| `image`, `wrist_image` | Current uint8 RGB image columns with HF image metadata |
| `state` | 8-dimensional LIBERO state |
| `actions` | 7-dimensional action |
| `episode_index`, `frame_index`, `timestamp`, `task_index` | Episode boundaries and instruction lookup |

History windows and future t+10 images are read within each episode; invalid
future targets are masked. Per-frame RGB is required, not MP4 fields or cached
latents without masks. Keep image orientation, action convention and task prompts
consistent when preparing data. Retired cached-latent converters and repair scripts have been removed; prepare
per-step RGB data for the current online pipeline.

```bash
export LIBERO_DATASET_DIR=/path/to/libero_lerobot
uv run --no-sync python scripts/compute_consis_norm_stats.py
```

Stats are computed from state/action columns without decoding RGB or loading
teachers. Match `gripper_is_binary` and `gripper_one_is_open` to your source data.
Statistics are copied into saved checkpoints.

## Teachers and base checkpoint

Set paths in `.env.local` using `.env.example`. Supply the matching CLEVRER
VideoSAUR checkpoint, VGGT aggregator, Depth Anything V2 and V-JEPA 2 code/weights,
and the native PI05 base PyTorch weights. All teacher encoders are frozen and
loaded online on each training rank. Teacher batching changes microbatch size,
not which examples receive supervision. The provided teacher loaders are tailored
to these exact backbone families, not arbitrary replacement checkpoints.

```bash
LIBERO_DATASET_DIR=/path/to/libero_lerobot \
  BASE_WEIGHT_DIR=/path/to/pi05_base_pytorch \
  CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash scripts-sh/train_libero_consis.sh
```

The provided LIBERO launcher uses global batch 48, 80000 configured steps, ten
history frames, t+10 future targets, middle/deep alignment and loss weights 0.001.
The released weight snapshot is step **20000**, not the configured training end.
PI05's native action objective and 5e-5 constant-after-warmup schedule are retained.
The `ema_decay` config is accepted by upstream configuration, but the PyTorch
trainer does not implement EMA. Gradient checkpointing is enabled by the trainer.
Append CLI flags for routine overrides, e.g. `--batch-size 24 --num-workers 4`.

## Loss logs

Every 10 steps the training launcher writes interval means to
`checkpoints/<config>/<experiment>/metrics.jsonl`. Plot using:

```bash
uv run --no-sync python -m openpi.training.loss_logging \
  checkpoints/pi05_libero_consis/consis_v1 --smooth 20
```

Gray lines are interval means; teal lines are EMA 20 over log records. Training
loss does not establish benchmark convergence; compare saved checkpoints using
policy success rates. Resume training with the original checkpoint + optimizer,
not an inference-only release bundle.

## RoboTwin

`train_robotwin_consis.sh` is retained as an additional integration. Its current
launcher uses three cameras, horizon 50, 14-dimensional dual-arm joint actions,
ten history frames, t+50 targets, batch 32 and four ranks. Joint deltas and
absolute grippers use the base checkpoint's normalization; the launcher copies
that checkpoint's `norm_stats.json`. This is a separate configuration and is not
the LIBERO release checkpoint. See [RoboTwin](usage.md#robotwin).


Both public training examples use `pi05_base_pytorch` as the base-checkpoint
path name. Point it at the base weights and normalization matching the selected
embodiment. The directory name does not select robot action conventions.

```bash
ROBOTWIN_DATASET_DIR=/path/to/robotwin2.0/lerobot \
  BASE_WEIGHT_DIR=/path/to/pi05_base_pytorch \
  CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash scripts-sh/train_robotwin_consis.sh
```
