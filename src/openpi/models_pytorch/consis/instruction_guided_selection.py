"""Instruction-guided patch selection, paper Sec. 4.3 / Eqs. 15-17."""

import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812


class InstructionGuidedPatchSelector(nn.Module):
    """Select distinct current-frame patches with a straight-through estimator."""

    def __init__(self, num_patches, temperature=1.0):
        super().__init__()
        self.vision_topk = num_patches
        self.temp = temperature

    def compute_instruction_similarity(self, image_embeddings, text_embeddings, attention_mask=None):
        # image: [bs, N, D], text_embedding: [bs, M, D]
        normed_img = F.normalize(image_embeddings, p=2, dim=-1).bfloat16()
        normed_txt = F.normalize(text_embeddings, p=2, dim=-1).bfloat16()
        similarity_matrix = torch.bmm(normed_img, normed_txt.transpose(1, 2))  # [B, N, M]

        if attention_mask is not None:
            # The minimum value of cos similarity is -1.
            # Note that using -inf may cause average operation overflow under bf16,
            # so we use -1 for masking.
            similarity_matrix = similarity_matrix.masked_fill(~attention_mask.unsqueeze(1), -1)
        return similarity_matrix

    def straight_through_topk(self, scores, topk):
        batch_size, num_tokens = scores.shape
        topk = min(topk, num_tokens)
        scores_fp32 = scores.float()
        available = torch.ones(batch_size, num_tokens, device=scores.device, dtype=torch.bool)
        selections = []
        selected_indices = []

        for _ in range(topk):
            masked_scores = scores_fp32.masked_fill(~available, -1e9)
            soft_selection = F.softmax(masked_scores / self.temp, dim=-1)
            hard_index = masked_scores.argmax(dim=-1)
            hard_selection = F.one_hot(hard_index, num_classes=num_tokens).to(soft_selection.dtype)
            selection = hard_selection + soft_selection - soft_selection.detach() if self.training else hard_selection
            selections.append(selection)
            selected_indices.append(hard_index)
            available = available & (~F.one_hot(hard_index, num_classes=num_tokens).bool())

        selection_matrix = torch.stack(selections, dim=1)
        indices = torch.stack(selected_indices, dim=1)
        order = indices.argsort(dim=-1)
        indices = torch.gather(indices, 1, order)
        selection_matrix = torch.gather(
            selection_matrix,
            1,
            order.unsqueeze(-1).expand(-1, -1, num_tokens),
        )
        return selection_matrix, indices

    def select_instruction_guided_patches(
        self, vision_embedding, text_embedding, attention_mask=None, *, vision_mask=None
    ):
        similarity = self.compute_instruction_similarity(vision_embedding, text_embedding, attention_mask)

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).to(similarity.dtype)
            scores = (similarity * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
        else:
            scores = similarity.mean(dim=-1)

        if vision_mask is not None:
            scores = scores.masked_fill(~vision_mask.bool(), -1e9)
        return self.straight_through_topk(scores, self.vision_topk)
