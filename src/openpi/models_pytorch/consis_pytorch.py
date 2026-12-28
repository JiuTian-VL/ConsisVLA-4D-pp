"""Object-Guided History Fuser and Multi-Level Geometry Distiller components."""

import math

import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812

from openpi.models_pytorch.consis.instruction_guided_selection import InstructionGuidedPatchSelector
from openpi.models_pytorch.consis.vendor_vggt.heads.utils import create_uv_grid
from openpi.models_pytorch.consis.vendor_vggt.heads.utils import position_grid_to_embed

VIEWS = ("base_0_rgb", "left_wrist_0_rgb")
GROUPS = ("shallow", "middle", "deep")


def geometry_stage_layers(depth, group):
    """Multi-Level Geometry Distiller stage matching (paper Eq. 6)."""
    if depth % 3 or depth < 3:
        raise ValueError(f"Forcing needs a depth divisible by three, got {depth}.")
    start = GROUPS.index(group) * (depth // 3)
    return tuple(range(start + 1, start + depth // 3 + 1))


def resample_geometry_teacher_grid(teacher, *, target_side=16, use_pe=True):
    batch, views, count, dim = teacher.shape
    side = math.isqrt(count)
    if side * side != count:
        raise ValueError("VGGT target must contain an ordered square patch grid.")
    grid = teacher.detach().float().reshape(batch * views, side, side, dim).permute(0, 3, 1, 2)
    if use_pe:
        uv = create_uv_grid(side, side, aspect_ratio=1.0, dtype=grid.dtype, device=grid.device)
        grid = grid + 0.1 * position_grid_to_embed(uv, dim).permute(2, 0, 1)[None]
    grid = F.interpolate(grid, size=(target_side, target_side), mode="bilinear", align_corners=True)
    return grid.flatten(2).transpose(1, 2).reshape(batch, views, target_side * target_side, dim)


def pool_selected_patches_by_slot(selected, indices, slot_masks):
    """Assign selected patches using current-frame masks; empty slots stay exactly zero.

    slot_masks: [B, S, H, W] probabilities. Resize probabilities before argmax;
    integer labels must never be interpolated. Assignment is frozen, but selected
    features retain the sampler's straight-through gradients.
    """
    masks = F.interpolate(slot_masks.detach().float(), size=(16, 16), mode="bilinear", align_corners=False)
    assignment = masks.flatten(2).argmax(dim=1).gather(1, indices)
    membership = F.one_hot(assignment, num_classes=masks.shape[1]).to(selected.dtype)
    counts = membership.sum(dim=1).unsqueeze(-1)
    pooled = torch.bmm(membership.transpose(1, 2), selected)
    return pooled / counts.clamp_min(1)


class ObjectGuidedHistoryFuser(nn.Module):
    """Object-Guided History Fuser, Sec. 4.3 / Eqs. 15-22.

    Retain all current patches; append slot-major, chronological history tokens.
    """

    def __init__(self, config, width):
        super().__init__()
        self.config = config
        self.sampler = InstructionGuidedPatchSelector(
            num_patches=config.consis_topk_tokens_per_view, temperature=config.consis_sampler_temperature
        )
        self.video_projector = nn.Sequential(
            nn.Linear(width + config.consis_video_latent_dim, width), nn.GELU(), nn.Linear(width, width)
        )
        times = torch.arange(config.consis_video_history_frames, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
        time_encoding = torch.zeros(config.consis_video_history_frames, width)
        time_encoding[:, 0::2] = torch.sin(times * frequencies)
        time_encoding[:, 1::2] = torch.cos(times * frequencies[: width // 2])
        self.register_buffer("time_encoding", time_encoding, persistent=False)

    def forward(self, siglip, slots, masks, language, language_mask, *, patch_masks=None):
        batch, views, patches, width = siglip.shape
        expected = (
            batch,
            views,
            self.config.consis_video_history_frames,
            self.config.consis_num_slots,
            self.config.consis_video_latent_dim,
        )
        if slots.shape != expected or masks.shape[:3] != expected[:2] + (self.config.consis_num_slots,):
            raise ValueError(f"Invalid slot features/masks: {slots.shape}, {masks.shape}; expected slots {expected}.")
        if patches != 256:
            raise ValueError("Consis retains the full 256-patch image grid.")
        fused, selected_indices = [], []
        for view in range(views):
            selection, indices = self.sampler.select_instruction_guided_patches(
                siglip[:, view],
                language,
                language_mask,
                vision_mask=patch_masks[:, view] if patch_masks is not None else None,
            )
            selected = torch.bmm(selection.to(siglip.dtype), siglip[:, view])
            pooled = pool_selected_patches_by_slot(selected, indices, masks[:, view])
            history = slots[:, view].permute(0, 2, 1, 3)  # [B, slot, time, D]
            visual = pooled[:, :, None].expand(-1, -1, history.shape[2], -1)
            joined = torch.cat([visual, history.to(visual.dtype)], dim=-1)
            projected = self.video_projector(joined.to(self.video_projector[0].weight.dtype)).to(siglip.dtype)
            projected = projected + 0.1 * self.time_encoding.to(projected.dtype)[None, None]
            fused.append(projected.flatten(1, 2))
            selected_indices.append(indices)
        return siglip, torch.stack(fused, dim=1), torch.stack(selected_indices, dim=1)


class GatedPolicyAggregation(nn.Module):
    """Multi-Level Geometry Distiller: gated policy aggregation (Eqs. 7-8)."""

    def __init__(self, input_dim, hidden_dim, target_dim):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.projector = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, target_dim))
        self.gate = nn.Linear(input_dim, target_dim)
        for layer in self.projector:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, hidden):
        hidden = hidden.to(self.norm.weight.dtype)
        return torch.sigmoid(self.gate(hidden)) * self.projector(self.norm(hidden))


class LearnedTeacherRoundWeighting(nn.Module):
    """Multi-Level Geometry Distiller: learned teacher-round weighting (Eqs. 10-12)."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, features):
        # Input [B, view, layer, patch, D]. Detach the backbone, not this weighted target.
        features = features.detach().to(self.scorer[0].weight.dtype)
        logits = self.scorer(features.mean(dim=-2)).squeeze(-1)
        weights = logits.float().softmax(dim=2)
        target = (features * weights[..., None, None]).sum(dim=2)
        return target, weights


def geometry_alignment_loss(student, teacher, view_masks):
    if student.shape != teacher.shape:
        raise ValueError(f"Alignment mismatch: {student.shape} vs {teacher.shape}.")
    loss = 1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=-1)
    mask = view_masks.bool()
    if mask.ndim == 2:
        mask = mask[..., None]
    mask = mask.expand_as(loss)
    return (loss.masked_fill(~mask, 0).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)).mean()


class FeatureChangeHead(nn.Module):
    """Per-view, per-space output head of the Dual-Space Change Predictor (Eq. 27)."""

    def __init__(self, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x.to(self.net[0].weight.dtype)).to(x.dtype)
