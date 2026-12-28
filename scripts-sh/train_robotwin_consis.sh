#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source scripts-sh/_common.sh
: "${CONSIS_VIDEOSAUR_CKPT:?Set the CLEVRER VideoSAUR checkpoint path}"
export CONSIS_VGGT_CKPT="${CONSIS_VGGT_CKPT:-$PWD/assets/teachers/vggt_aggregator.pt}"
export CONSIS_DEPTH_ROOT="${CONSIS_DEPTH_ROOT:-$PWD/third_party/consisvla_rlds_builder}"
export CONSIS_DEPTH_CKPT="${CONSIS_DEPTH_CKPT:-$PWD/assets/teachers/depth_anything_v2_vitb.pth}"
export CONSIS_VJEPA_ROOT="${CONSIS_VJEPA_ROOT:-$PWD/third_party/vjepa2}"
export CONSIS_VJEPA_CKPT="${CONSIS_VJEPA_CKPT:-$PWD/assets/teachers/vjepa2-ac-vitg.pt}"

# Reuse the checkpoint quantile statistics for delta joints and absolute grippers.
export ROBOTWIN_DATASET_DIR="${ROBOTWIN_DATASET_DIR:-$PWD/data/robotwin2.0/lerobot}"
BASE_WEIGHT_DIR="${BASE_WEIGHT_DIR:-${ROBOTWIN_BASE_WEIGHT_DIR:-$PWD/assets/base/pi05_base_pytorch}}"

STATS=assets/pi05_robotwin_consis/robotwin_images_consis/norm_stats.json
if [[ ! -f "$STATS" ]]; then
    mkdir -p "$(dirname "$STATS")"
    cp "$BASE_WEIGHT_DIR/norm_stats.json" "$STATS"
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" uv run --no-sync torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-4}" scripts/train_pytorch.py pi05_robotwin_consis \
    --exp-name consis_robotwin_v1 \
    --num-train-steps 80000 \
    --batch-size 32 \
    --seed 42 \
    --num-workers "${NUM_WORKERS:-8}" \
    --log-interval 10 \
    --save-interval 5000 \
    --keep-period 5000 \
    --no-wandb-enabled \
    --data.repo-id "$ROBOTWIN_DATASET_DIR" \
    --data.assets.asset-id robotwin_images_consis \
    --model.consis-num-views 3 \
    --model.action-horizon 50 \
    --model.consis-siglip-tokens-per-view 256 \
    --model.consis-topk-tokens-per-view 64 \
    --model.consis-video-history-frames 10 \
    --model.consis-sampler-temperature 1.0 \
    --model.consis-future-tokens-per-view 16 \
    --model.consis-future-vjepa-loss-weight 0.001 \
    --model.consis-current-depth-loss-weight 0.001 \
    --model.consis-vggt-weight-path "$CONSIS_VGGT_CKPT" \
    --model.consis-video-encoder-cfg src/openpi/models_pytorch/consis/vendor_videosaur/src/videosaur/configs/inference/clevrer_dinov2.yml \
    --model.consis-alignment-groups middle deep \
    --model.consis-vggt-image-size 518 \
    --model.consis-alignment-use-pe \
    --model.consis-alignment-loss-weight 0.001 \
    --model.consis-alignment-hidden-dim 4096 \
    --model.consis-teacher-batch-size 24 \
    --model.consis-future-frame-offset 50 \
    --model.consis-depth-root "$CONSIS_DEPTH_ROOT" \
    --model.consis-depth-checkpoint "$CONSIS_DEPTH_CKPT" \
    --model.consis-vjepa-root "$CONSIS_VJEPA_ROOT" \
    --model.consis-vjepa-checkpoint "$CONSIS_VJEPA_CKPT" \
    --pytorch-weight-path "$BASE_WEIGHT_DIR" \
    --ema-decay 0.999 \
    --lr-schedule.warmup-steps 10000 \
    --lr-schedule.peak-lr 5e-5 \
    --lr-schedule.decay-steps 1000000 \
    --lr-schedule.decay-lr 5e-5 \
    --optimizer.b1 0.9 \
    --optimizer.b2 0.95 \
    --optimizer.eps 1e-8 \
    --optimizer.weight-decay 1e-10 \
    --optimizer.clip-gradient-norm 1.0 \
    "$@"
