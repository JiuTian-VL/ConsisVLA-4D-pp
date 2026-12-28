<div align="center">

<h2>ConsisVLA-4D++: Learning Intrinsic Spatiotemporal Consistency for Robotic Manipulation via Geometry Distillation and History-Conditioned Prediction</h2>

<a href="https://rshaojimmy.github.io/OrionLab/index.html">Rui Shao</a>, <a href="https://liwei-2013.github.io/">Wei Li</a>, <a href="https://minijie3.github.io/">Jie He</a>, <a href="https://zls030726.github.io/">Lingsen Zhang</a>, <a href="https://liqiangnie.github.io/">Liqiang Nie</a>

School of Computer Science and Technology, Harbin Institute of Technology, Shenzhen

</div>

<h3 align="center">
<strong>
⭐ Give us a star if you like it! ⭐
<br>
✨If you find this work useful for your research, please kindly cite our paper.✨
</strong>
</h3>

## Introduction

<p align="center">
  <img src="docs/images/1_motivation.png" width="100%" alt="ConsisVLA-4D++ motivation: spatial consistency (present), temporal consistency (past) and temporal consistency (future)">
</p>

ConsisVLA-4D++ builds on π₀.₅ to help a robot reason about the current scene, distinguish task phases from object motion, and anticipate what its actions will change.

1. **Multi-Level Geometry Distiller** aligns the middle and deep layers of PaliGemma with the corresponding stages of VGGT during training.
2. **Object-Guided History Fuser** selects 64 instruction-relevant patches per view and pools them by object slot. It combines each pooled feature with its 10-frame VideoSAUR trajectory, adding 70 history tokens alongside the 256 current image tokens per view.
3. **Dual-Space Change Predictor** trains two world experts to predict changes in depth and video features between the current frame and a future frame.

At inference, the action expert uses the current images, fused histories, instruction and robot state. Geometry distillation and change prediction run only during training.

## Create the Environment

Use Linux, a CUDA GPU and [uv](https://docs.astral.sh/uv/). The setup script installs the Python 3.11 environment and applies the OpenPI patches for Transformers 4.53.2.

```bash
bash scripts-sh/setup_consis.sh
```

[Environment variables and encoder downloads](docs/usage.md#installation-and-resources)

## Install External Robot Dependencies

### LIBERO

Install the simulator in a separate Python 3.8 environment.

```bash
git submodule update --init third_party/libero
uv venv --python 3.8 examples/libero/.venv
uv pip sync --python examples/libero/.venv/bin/python \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
uv pip install --python examples/libero/.venv/bin/python \
  -e packages/openpi-client -e third_party/libero
```

### LIBERO-Plus and RoboTwin

Set `LIBERO_PLUS_ROOT` to the LIBERO-Plus checkout. For RoboTwin, set `ROBOTWIN_ROOT` and `ROBOTWIN_PYTHON` to the simulator checkout and its Python executable.

## Prepare Data and Checkpoints

Model weights are available on [Hugging Face](https://huggingface.co/liwei2013/ConsisVLA-4D-pp).

For evaluation, point `CKPT_DIR` to the **20,000-step LIBERO checkpoint**. Keep the two entries together for offline inference.

```text
pi05_libero_consis/
├── model.safetensors
└── assets/             # normalization, model config, VideoSAUR, DINOv2 and tokenizer
```

[Export a training checkpoint for inference](docs/usage.md#checkpoint-export)

For fine-tuning, prepare the raw RGB LeRobot dataset and the initial PI05 PyTorch weights. Copy [`.env.example`](.env.example) to `.env.local` and set the VGGT, Depth Anything V2 and V-JEPA 2 paths. [LIBERO data format](docs/training.md#libero-data) · [Teacher requirements](docs/training.md#teachers-and-base-checkpoint)

```bash
bash scripts-sh/download_videosaur.sh
export CONSIS_VIDEOSAUR_CKPT="$PWD/assets/teachers/videosaur.ckpt"
```

## Fine-Tune

### LIBERO

```bash
LIBERO_DATASET_DIR=/path/to/libero_lerobot \
  BASE_WEIGHT_DIR=/path/to/pi05_base_pytorch \
  CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash scripts-sh/train_libero_consis.sh
```

### RoboTwin 2.0

Use base weights with the matching RoboTwin joint and gripper normalization. [RoboTwin training settings](docs/training.md#robotwin)

```bash
ROBOTWIN_DATASET_DIR=/path/to/robotwin2.0/lerobot \
  BASE_WEIGHT_DIR=/path/to/pi05_base_pytorch \
  CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash scripts-sh/train_robotwin_consis.sh
```

[Plot training losses](docs/training.md#loss-logs)

## Evaluate

### LIBERO and LIBERO-Plus

Start the policy server in one terminal. [Policy inputs and video history](docs/usage.md#serving-and-inputs)

```bash
CUDA_VISIBLE_DEVICES=0 CKPT_DIR=/path/to/pi05_libero_consis \
  bash scripts-sh/deploy_libero_consis.sh
```

Run the evaluator in another terminal. The first command runs Spatial only. The second runs all four LIBERO suites. The third runs LIBERO-Plus.

```bash
SUITES=libero_spatial bash scripts-sh/eval_libero_consis.sh
bash scripts-sh/eval_libero_consis.sh
LIBERO_PLUS_ROOT=/path/to/LIBERO-plus bash scripts-sh/eval_libero_plus_consis.sh
```

LIBERO defaults to 8 shards and 50 trials per task. LIBERO-Plus defaults to 5 shards and one trial per variant. Use `RESUME=1` to continue a saved run. [Evaluation options and output paths](docs/usage.md#libero--libero-plus)

### RoboTwin 2.0

Start the server with the RoboTwin checkpoint, then run the matching evaluator in a separate terminal.

```bash
CKPT_DIR=/path/to/robotwin_checkpoint PORT=58685 bash scripts-sh/deploy_robotwin_consis.sh
CKPT_DIR=/path/to/robotwin_checkpoint bash scripts-sh/eval_robotwin_consis_clean.sh
```

For randomized evaluation, use server port `58686` and `scripts-sh/eval_robotwin_consis_randomized.sh`. [Parallel evaluation and smoke tests](docs/usage.md#robotwin)

## Visualization

Two probes of the learned representation: one along the temporal axis (object history) and one along the spatial axis (multi-view geometry).

### Temporal Consistency

<p align="center">
  <img src="docs/images/9_his.png" width="100%" alt="Temporal evolution of object-centric slots and world-expert attention">
</p>

*Temporal evolution of object-centric slots and world-expert attention.* Left: seven color-coded VideoSAUR slots and their corresponding attention maps on the current frame. Right: each row shows one slot over ten consecutive frames (`t−9` to `t`), and the percentage under each frame is the attention weight assigned by the depth and video world experts. Slots bound to task-relevant objects keep a stable identity and a steady or growing weight, and their attention stays on the same physical region as the scene evolves. The fused history tokens therefore describe *which phase* the current frame belongs to, instead of being a generic stack of past frames.

### Spatial Consistency

<p align="center">
  <img src="docs/images/11_3d.png" width="100%" alt="Perturbed-view spatial correspondence">
</p>

*Perturbed-view spatial correspondence.* Each panel shows a nominal camera (A) and a perturbed camera (B) in a common 3D scene. RGB observations are drawn from LIBERO-Plus settings with diverse perturbations beyond camera pose, and the color-coded lines link each numbered 3D scene point to its corresponding location in both image planes. Corresponding points land on the same object part in both views, so the geometry-distilled features describe the scene in a view-independent way rather than memorizing a single camera.

## Acknowledgments

Our implementation builds on [OpenPI](https://github.com/Physical-Intelligence/openpi), [VideoSAUR](https://github.com/martius-lab/videosaur), [C-JEPA](https://github.com/galilai-group/cjepa) and [VGGT](https://github.com/facebookresearch/vggt). [Third-party notices](THIRD_PARTY_NOTICES.md)
