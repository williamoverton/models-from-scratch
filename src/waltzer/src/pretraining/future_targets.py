"""Auxiliary predictions from causal phrase and concept states."""

import torch
from torch import nn
from torch.nn import functional as F

from .pretrain_packs import IGNORE_TARGET


class FutureTargets(nn.Module):
    """Score shifted targets under the trainer's autocast context."""

    def __init__(self, dim: int, objective: str):
        super().__init__()
        if objective not in ("bow", "semantic", "contrastive"):
            raise ValueError(f"Unknown future objective: {objective}")
        self.objective = objective
        self.phrase = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False))
        self.concept = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False))

    def forward(self, phrases: torch.Tensor, concepts: torch.Tensor, targets: torch.Tensor,
                token_weight: torch.Tensor, eod: int, phrase_positions=None, concept_positions=None) -> torch.Tensor:
        phrase = self._loss(self.phrase, phrases, targets, token_weight, eod, 4, phrase_positions)
        concept = self._loss(self.concept, concepts, targets, token_weight, eod, 16, concept_positions)
        return 0.1 * (phrase + concept)

    def _loss(self, head: nn.Module, states: torch.Tensor, targets: torch.Tensor,
              token_weight: torch.Tensor, eod: int, stride: int, positions: torch.Tensor | None) -> torch.Tensor:
        width = 4 * stride
        if targets.size(1) < width:
            # Keep both heads connected to autograd even for short contexts.
            return head(states[:, :0]).float().sum()

        if positions is None:
            windows = targets.unfold(1, width, stride)
        else:
            # Ignore padded anchors and partial windows just as for the fixed stride.
            last = targets.size(1) - width
            starts = positions.clamp(0, last)
            windows = targets.unfold(1, width, 1).gather(1, starts.unsqueeze(-1).expand(-1, -1, width))
            windows.masked_fill_(((positions < 0) | (positions > last)).unsqueeze(-1), IGNORE_TARGET)
        keep = (windows == eod).cumsum(-1) == 0
        keep &= windows != IGNORE_TARGET
        ids = windows.masked_fill(~keep, 0).long()
        prediction = head(states[:, :windows.size(1)])
        if self.objective == "bow":
            scores = F.linear(prediction, token_weight)
            log_probs = F.log_softmax(scores, dim=-1).gather(-1, ids)
            return -log_probs.masked_fill(~keep, 0).sum(dtype=torch.float32) / keep.sum().clamp_min(1)

        # Pool directly into one vector per window rather than expanding to [B,N,W,D].
        counts = keep.sum(-1)
        weight = token_weight.detach()
        sums = F.embedding_bag(ids.flatten(0, 1), weight, mode="sum",
                               per_sample_weights=keep.flatten(0, 1).to(weight.dtype))
        means = sums.view_as(prediction).float() / counts.clamp_min(1).unsqueeze(-1)
        target = F.normalize(means, dim=-1)
        query = F.normalize(prediction.float(), dim=-1, eps=1e-4)
        valid = counts > 0
        if self.objective == "semantic":
            loss = 1 - (query * target).sum(-1)
        else:
            # Compare only matching anchors across rows: no overlapping same-row negatives.
            scores = torch.bmm(query.transpose(0, 1), target.permute(1, 2, 0)) / 0.1
            # A finite floor keeps log_softmax defined even when the whole batch is padding.
            scores.masked_fill_(~valid.T.unsqueeze(1), torch.finfo(scores.dtype).min)
            loss = -F.log_softmax(scores, dim=-1).diagonal(dim1=1, dim2=2).T
        return loss.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
