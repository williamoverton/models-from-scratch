"""Process contextual anchors every four and sixteen tokens, retaining both skip paths."""

from dataclasses import dataclass

import torch
from torch import nn

from shared.config import Loop, ModelConfig
from shared.model import LanguageModel, _apply_block

from .future_targets import FutureTargets


@dataclass(frozen=True)
class HierarchyConfig(ModelConfig):
    """Use attention at both slower rates so repeated cache writes are idempotent."""

    future_objective: str = 'none'
    block_schedule: tuple = (
        'global', 'convolution', 'global',
        'global', Loop(('global',) * 6, passes=2), 'global',
        'convolution', 'global', 'convolution',
    )


def _anchor(vectors, states, step):
    """Sample 0, 4, 8, …; in a decode graph retain the last completed anchor."""
    if states is None:
        return vectors[:, ::4], None
    cache = next(states)
    if step is None:
        anchors = vectors[:, ::4]
        cache.history = anchors[:, -1:].clone()
        return anchors, None
    # A fixed graph can revisit a coarse position, but not advance it early.
    cache.history.copy_(torch.where(step.position % 4 == 0, vectors, cache.history))
    return cache.history, cache.graph.step(step.position // 4)


class HierarchyModel(LanguageModel):
    """Route the latest available coarse state back to each finer position."""

    def __init__(self, vocab_size: int, config: HierarchyConfig):
        super().__init__(vocab_size, config)
        self.to_phrase = nn.LayerNorm(config.embedding_dim)
        self.to_token = nn.LayerNorm(config.embedding_dim)
        self.future = (None if config.future_objective == 'none' else
                       FutureTargets(config.embedding_dim, config.future_objective))

    def _levels(self, vectors, states=None, step=None):
        """Return token, phrase and concept states, never reading a future group."""
        first, conv, last, down, loop, up, *phrase_loops, out_conv, out_attn, finish = self.blocks
        for block in (first, conv, last):
            vectors = _apply_block(block, vectors, states, step)
        phrases, phrase_step = _anchor(vectors, states, step)
        phrases = _apply_block(down, phrases, states, phrase_step)
        anchors, concept_step = _anchor(phrases, states, phrase_step)
        concepts = loop._run_passes(anchors, states, concept_step)

        # The skips carry all intervening tokens, including an unfinished group.
        message = self.to_phrase(concepts)
        if step is None:
            message = message.repeat_interleave(4, dim=1)[:, :phrases.size(1)]
        phrases = _apply_block(up, phrases + message, states, phrase_step)
        for phrase_loop in phrase_loops:
            phrases = phrase_loop._run_passes(phrases, states, phrase_step)
        message = self.to_token(phrases)
        if step is None:
            message = message.repeat_interleave(4, dim=1)[:, :vectors.size(1)]
        vectors = vectors + message
        for block in (out_conv, out_attn, finish):
            vectors = _apply_block(block, vectors, states, step)
        return vectors, phrases, concepts

    def hidden(self, token_ids):
        """Use only the token states for validation and inference."""
        return self._levels(self.embeddings(token_ids))[0]

    def supervised(self, token_ids, targets, eod):
        """Attach future labels only after computing the full causal forward pass."""
        hidden, phrases, concepts = self._levels(self.embeddings(token_ids))
        return hidden, self.future(phrases, concepts, targets, self.embeddings.token_embedding.weight, eod)

    def _forward_cached_blocks(self, vectors, states, step):
        """Use one cache clock per scale in the existing CUDA decode graph."""
        hidden, _, _ = self._levels(vectors, states, step)
        return self.logits(hidden[:, -1])
