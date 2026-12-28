# Usage

## Installation and resources

Use separate environments for the model server and simulators. The model setup is:

```bash
git submodule update --init --recursive
bash scripts-sh/setup_consis.sh
uv run --no-sync python scripts/patch_transformers.py --check
```

The setup installs the pinned environment and five required Transformers 4.53.2
replacements. Maintained launchers set `USE_TF=0`, `TRANSFORMERS_NO_TF=1` and
`JAX_PLATFORMS=cpu`. A trusted local `.env.local`, based on `.env.example`, supplies
machine paths and is excluded from releases.

A complete inference bundle discovers VideoSAUR, DINOv2 and tokenizer resources
inside `assets/`. For an original training checkpoint, obtain the matching encoder:

```bash
bash scripts-sh/download_videosaur.sh
export CONSIS_VIDEOSAUR_CKPT="$PWD/assets/teachers/videosaur.ckpt"
```

The script uses the verified
[C-JEPA CLEVRER VideoSAUR file](https://huggingface.co/HazelNam/CJEPA/blob/main/clevrer_videosaur_model.ckpt)
and checks its SHA-256. DINOv2 normally loads `facebook/dinov2-small`, and the
PaliGemma tokenizer loads `gs://big_vision/paligemma_tokenizer.model`. Bundled local
copies support offline deployment. Provenance and license declarations are in
[licenses/encoder_provenance.json](../licenses/encoder_provenance.json).

## Checkpoint export

```bash
uv run --no-sync python scripts/export_consis_checkpoint.py \
  checkpoints/pi05_libero_consis/consis_v1/20000 \
  --output releases/pi05_libero_consis \
  --videosaur-checkpoint /path/to/clevrer_videosaur_model.ckpt \
  --dinov2-dir /path/to/dinov2-small-snapshot \
  --tokenizer /path/to/paligemma_tokenizer.model
```

Choose a new output directory. The tensor file is copied byte-for-byte; original
training snapshots and optimizers remain in place. Exported `metadata.json`,
`manifest.json`, **norm stats**, encoder assets and required license notices all
live under `assets/`. Only `model.safetensors` and `assets/` remain at the root.
The manifest records paths relative to the bundle root.

DINOv2/tokenizer arguments are optional when upstream cache/download access is
available. The DINOv2 snapshot needs `config.json` and `model.safetensors`.
Explicit `CONSIS_VIDEOSAUR_CKPT`, `CONSIS_DINOV2_PATH`, `CONSIS_TOKENIZER_PATH` and
`CONSIS_VIDEO_ENCODER_CFG` override bundled resources; unset stale paths when
moving a complete bundle. Legacy root metadata and namespaced norm stats remain
readable. Load checkpoints only from trusted sources; original `metadata.pt` and
VideoSAUR checkpoints use PyTorch serialization. Resume training from the original training snapshot, not this bundle.

```bash
uv run --no-sync python scripts/check_release.py --bundle releases/pi05_libero_consis
```

## Serving and inputs

```bash
CUDA_VISIBLE_DEVICES=0 PORT=58585 CKPT_DIR=/path/to/pi05_libero_consis \
  bash scripts-sh/deploy_libero_consis.sh
```

The websocket service has no application authentication/TLS; use a trusted local
network or tunnel. `http://127.0.0.1:58585/healthz` checks liveness.

| Input | LIBERO convention |
|---|---|
| `observation/image`, `observation/wrist_image` | Current RGB, uint8 HWC, normally 224x224x3 |
| `observation/video_history`, `observation/wrist_video_history` | Chronological RGB history `[10,256,256,3]` |
| `observation/state` | 8 raw values: eef position, axis-angle rotation, two gripper qpos |
| `prompt` | Task instruction |

Collect history after every executed environment action, including between
5-step replans. Right-pad short clips by repeating the latest frame and reset at
episode boundaries. Raw simulator images are rotated 180 degrees once by the
client; prepared dataset images already have the training orientation. Outputs
are `[10,7]` LIBERO actions; execute the first five before replanning.

## LIBERO / LIBERO-Plus

Install standard LIBERO in a separate Python 3.8 environment:

```bash
uv venv --python 3.8 examples/libero/.venv
uv pip sync --python examples/libero/.venv/bin/python \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
uv pip install --python examples/libero/.venv/bin/python \
  -e packages/openpi-client -e third_party/libero
```

Start the policy server, then evaluate:

```bash
PYTHON_BIN="$PWD/examples/libero/.venv/bin/python" CUDA_VISIBLE_DEVICES=1 \
  PORT=58585 NUM_SHARDS=8 NUM_TRIALS=50 bash scripts-sh/eval_libero_consis.sh

LIBERO_PLUS_ROOT=/path/to/LIBERO-plus PYTHON_BIN="$PWD/examples/libero/.venv/bin/python" \
  CUDA_VISIBLE_DEVICES=1 PORT=58585 NUM_SHARDS=5 NUM_TRIALS=1 \
  bash scripts-sh/eval_libero_plus_consis.sh
```

Plus needs its separately installed package/assets. Evaluation launchers generate
local simulator paths. EGL requires a working NVIDIA/headless OpenGL setup;
video export requires FFmpeg. The suites are processed serially, shards in parallel.
Use `SUITES=libero_spatial`, `libero_object`, `libero_goal` or `libero_10` to select.
`PORTS` can assign one policy server per shard.

Standard results are under `eval_logs/consis_slot_fusion_delta_sla`; Plus results
under `eval_logs/libero_plus_consis`. Each suite contains per-shard JSON/logs and
`summary.json`. Videos use matching subdirectories under `eval_videos/`.

```bash
RESUME=1 DRY_RUN=1 SUITES=libero_10 bash scripts-sh/eval_libero_plus_consis.sh
RESUME=1 SUITES=libero_10 bash scripts-sh/eval_libero_plus_consis.sh
```

Keep the original checkpoint, shard count, trials, seed and output directory when
resuming. Saved successes and failures are skipped; original JSONs are backed up.

## RoboTwin

RoboTwin uses a separate checkpoint, three cameras and its own simulator Python.
Set `ROBOTWIN_ROOT` and `ROBOTWIN_PYTHON` in `.env.local`. To run clean/randomized
in parallel, start two policy instances and two evaluators in separate terminals:

```bash
CUDA_VISIBLE_DEVICES=0 PORT=58685 CKPT_DIR=/path/to/robotwin_checkpoint \
  bash scripts-sh/deploy_robotwin_consis.sh
CUDA_VISIBLE_DEVICES=2 PORT=58686 CKPT_DIR=/path/to/robotwin_checkpoint \
  bash scripts-sh/deploy_robotwin_consis.sh

CUDA_VISIBLE_DEVICES=1 PORT=58685 bash scripts-sh/eval_robotwin_consis_clean.sh
CUDA_VISIBLE_DEVICES=3 PORT=58686 bash scripts-sh/eval_robotwin_consis_randomized.sh
```

Each setting defaults to 50 tasks x 100 episodes. Use `TASKS="press_stapler click_bell"`
and `EVAL_EPISODES=1` for smoke runs, or `DRY_RUN=1` to list tasks without starting
simulation. Clean/randomized have separate output roots, summaries and locks;
completed episodes are skipped. `--no-save-video` disables recording while
retaining the RGB history required by the policy.

## Inference check

```bash
uv run --no-sync python scripts/smoke_consis_inference.py /path/to/bundle \
  --output /tmp/current.npz --reference /tmp/original.npz
```

The reference comes from the same fixed-input script before a change. It seeds
slots after encoder construction and uses zero flow noise, comparing actions,
slots, masks, selected indices and fused history tokens. Exact equality is tested
on the same software/hardware; other stacks need their own tolerance checks.
