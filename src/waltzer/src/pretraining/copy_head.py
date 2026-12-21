"""A causal pointer alongside the ordinary vocabulary head, inspired by arXiv:2610.19247."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from shared.config import ModelConfig
from shared.model import LanguageModel

from .hierarchy import HierarchyConfig, HierarchyModel
from .pretrain_packs import IGNORE_TARGET


@dataclass(frozen=True)
class CopyConfig(ModelConfig):
    """Add a small context pointer to the flat looping model."""

    copy_dim: int = 64


@dataclass(frozen=True)
class CopyHierarchyConfig(HierarchyConfig):
    """Point at token states after the hierarchy expands, not at compressed positions."""

    copy_dim: int = 64


class CopyHead(nn.Module):
    """Assign probability mass to previous positions, with a sink returning mass to the LM."""

    def __init__(self, dim, width):
        super().__init__()
        self.query = nn.Linear(dim, width, bias=False)
        self.key = nn.Linear(dim, width, bias=False)
        self.gate = nn.Linear(dim, 1)
        nn.init.constant_(self.gate.bias, -2.0)
        self.sink = nn.Parameter(torch.zeros(width))

    def forward(self, states, keys, mask=None):
        """Return [batch, query, context] copy mass; the current input is a legal key."""
        query = self.query(states)
        scores = torch.bmm(query, keys.transpose(1, 2)).float() / sqrt(keys.size(-1))
        if mask is None:
            future = torch.ones(scores.shape[1:], device=scores.device, dtype=torch.bool).triu_(1)
            scores.masked_fill_(future, -torch.inf)
        else:
            scores = scores + mask
        sink = (query.float() * self.sink).sum(-1, keepdim=True) / sqrt(keys.size(-1))
        weights = torch.cat((scores, sink), dim=-1).softmax(-1)
        # Use a separate logistic gate instead of changing the checkpoint vocabulary.
        return weights[..., :-1] * self.gate(states).float().sigmoid()


class CopyOutput:
    """Share one prediction rule between flat and hierarchical research trunks."""

    def __init__(self, vocab_size, config):
        super().__init__(vocab_size, config)
        self.pointer = CopyHead(config.embedding_dim, config.copy_dim)

    def _mix(self, states, ids, mass):
        """Sum all occurrences of each token, including repeated names."""
        logits = self.prediction(states, self.embeddings.token_embedding.weight).float()
        base = logits.softmax(-1) * (1 - mass.sum(-1, keepdim=True)).clamp_min(0)
        mixed = base.scatter_add_(-1, ids, mass).clamp_min_(1e-30).log_()
        # The existing repetition penalty depends on the sign of each logit.
        # Restore the LM's offset so a closed pointer leaves sampling unchanged.
        return mixed + logits.logsumexp(-1, keepdim=True)

    def scores(self, token_ids, vectors, selection=...):
        """Select predictions only after computing pointer keys from the full context."""
        states = self.final_norm(vectors)
        mass = self.pointer(states, self.pointer.key(states))
        ids = token_ids[:, None, :].expand_as(mass)
        return self._mix(states[selection], ids[selection], mass[selection])

    def copy_loss(self, inputs, vectors, targets, reduction):
        """Compute the exact target mixture without another [batch, time, vocab] buffer."""
        states = self.final_norm(vectors)
        mass = self.pointer(states, self.pointer.key(states))
        copied = (mass * (inputs[:, None, :] == targets[:, :, None])).sum(-1)
        logits = self.prediction(states, self.embeddings.token_embedding.weight)
        nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_TARGET,
                              reduction='none').view_as(targets)
        base = (1 - mass.sum(-1)).clamp_min(1e-30).log() - nll
        valid = targets != IGNORE_TARGET
        loss = -torch.logaddexp(base, copied.clamp_min(1e-30).log()).masked_fill(~valid, 0).sum()
        return loss if reduction == 'sum' else loss / valid.sum().clamp_min(1)

    def _cached_logits(self, token_ids, states, step):
        """Store one key and the corresponding input ID per token, not per loop pass."""
        vectors = self._cached_hidden(self.embeddings(token_ids), states, step)
        hidden = self.final_norm(vectors)
        keys = self.pointer.key(hidden)
        cache = next(states)
        if step is None:
            capacity = self.embeddings.context_length
            padding = capacity - token_ids.size(1)
            cache.kv = (F.pad(keys, (0, 0, 0, padding)), F.pad(token_ids, (0, padding)))
            mask = 0.0  # Only real prompt keys are used for this last-position query.
        else:
            key_buffer, id_buffer = cache.kv
            key_buffer.index_copy_(1, step.position, keys)
            id_buffer.index_copy_(1, step.position, token_ids)
            keys, token_ids = key_buffer, id_buffer
            mask = step.attention[key_buffer.size(1)][1]
        last = hidden[:, -1:]
        mass = self.pointer(last, keys, mask)
        return self._mix(last[:, 0], token_ids, mass[:, 0])


class CopyModel(CopyOutput, LanguageModel):
    """Full-resolution two-pass reader with a context pointer."""


class CopyHierarchy(CopyOutput, HierarchyModel):
    """Phrase reader with a full-resolution context pointer."""
