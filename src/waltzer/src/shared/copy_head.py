"""A causal pointer alongside the tied vocabulary head, inspired by arXiv:2610.19247."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class CopyHead(nn.Module):
    """Assign mass to previous positions, with a sink returning mass to the LM."""

    def __init__(self, dim: int, width: int):
        super().__init__()
        self.query = nn.Linear(dim, width, bias=False)
        self.key = nn.Linear(dim, width, bias=False)
        self.gate = nn.Linear(dim, 1)
        nn.init.constant_(self.gate.bias, -2.0)
        self.sink = nn.Parameter(torch.zeros(width))

    def forward(self, states, keys, mask=None):
        """The current input is a legal key. A single last-token query sees all real keys."""
        query = self.query(states)
        scores = torch.bmm(query, keys.transpose(1, 2)).float() / sqrt(keys.size(-1))
        if mask is not None:
            scores = scores + mask
        elif states.size(1) > 1:
            future = torch.ones(scores.shape[1:], device=scores.device, dtype=torch.bool).triu_(1)
            # Zero probability without introducing infinities in the forward failure trace.
            scores.masked_fill_(future, torch.finfo(scores.dtype).min)
        sink = (query.float() * self.sink).sum(-1, keepdim=True) / sqrt(keys.size(-1))
        weights = torch.cat((scores, sink), dim=-1).softmax(-1)
        return weights[..., :-1] * self.gate(states).float().sigmoid()

    @staticmethod
    def mix(logits, ids, mass):
        """Sum repeated occurrences and restore the LM offset for sign-sensitive repetition penalties."""
        logits = logits.float()
        base = logits.softmax(-1) * (1 - mass.sum(-1, keepdim=True)).clamp_min(0)
        mixed = base.scatter_add_(-1, ids, mass).clamp_min_(1e-30).log_()
        return mixed + logits.logsumexp(-1, keepdim=True)

    def loss(self, inputs, states, logits, targets, reduction):
        """Score the mixture without materializing position-by-position copy scores or masks."""
        from .copy_attention import copy_probabilities

        query = self.query(states)
        keys = self.key(states)
        sink_scores = (query.float() * self.sink).sum(-1) / sqrt(keys.size(-1))
        matched, sink = copy_probabilities(query, keys, inputs, targets, sink_scores)
        gate = self.gate(states).float().squeeze(-1).sigmoid()
        copied = gate * matched

        # The vocabulary gets the closed part of the gate and any mass assigned to the sink.
        nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
        base = ((1 - gate) + gate * sink).clamp_min(1e-30).log() - nll
        valid = targets != -100  # PyTorch cross-entropy ignore_index.
        log_prob = torch.logaddexp(base, copied.clamp_min(1e-30).log()).masked_fill(~valid, 0)
        if reduction == "none":
            return -log_prob
        if reduction == "sum":
            return -log_prob.sum()
        if reduction == "mean":
            return -log_prob.sum() / valid.sum().clamp_min(1)
        raise ValueError(f"Unknown loss reduction: {reduction}")
