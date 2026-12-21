"""Process fixed or content-selected causal anchors, retaining both skip paths."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from shared.config import Loop, ModelConfig
from shared.model import LanguageModel, LoopBlock, _apply_block

from .chunking import Router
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


@dataclass(frozen=True)
class RoutedConfig(HierarchyConfig):
    """Learn two approximately fourfold reductions on top of the existing tokenizer."""

    future_objective: str = 'contrastive'
    ratio_weight: float = 0.03


def _routed(router, vectors, states, step, parent):
    """Compact a prompt or advance one causal router clock in the decode graph."""
    if step is None:
        valid = (torch.ones(vectors.shape[:2], dtype=torch.bool, device=vectors.device)
                 if parent is None else parent.valid)
        route = router(vectors, valid)
        if states is None:
            return route.vectors, None, route, route.expand

        # Decode prefill is one prompt outside graph capture. Trim once per scale:
        # padded keys would evict real positions from later passes' local KV rings.
        length = int(route.valid.sum())
        route = replace(route, vectors=route.vectors[:, :length], valid=route.valid[:, :length],
                        indices=route.indices[:, :length])
        # Each scale remembers its own last input, decision, anchor and smoothed output.
        key, accepted, clock, anchor, average = (next(states) for _ in range(5))
        key.history = router.k(vectors[:, -1:])
        accepted.history = route.boundaries[:, -1:].clone()
        clock.history = route.indices.new_full((1,), length - 1)
        anchor.history = route.vectors[:, -1:].clone()

        def prefill(values):
            """Seed the recurrent smoother at the last valid anchor."""
            smoothed = route.smooth(values)
            average.history = smoothed[:, -1:].float().clone()
            return route.broadcast(smoothed)

        return route.vectors, None, route, prefill

    key, accepted, clock, anchor, average = (next(states) for _ in range(5))
    # A concept decision is made only when its parent emits a new phrase.
    probability = router.probability(router.q(vectors), key.history)
    emit = (probability >= 0.5) & ~accepted.history
    if parent is None:
        key.history.copy_(router.k(vectors))
        accepted.history.copy_(emit)
    else:
        emit = emit & parent
        key.history.copy_(torch.where(parent.unsqueeze(-1), router.k(vectors), key.history))
        accepted.history.copy_(torch.where(parent, emit, accepted.history))
    clock.history.add_(emit.view(1))
    anchor.history.copy_(torch.where(emit.unsqueeze(-1), vectors, anchor.history))

    def advance(values):
        """Do not apply the EMA twice when revisiting a coarse cache slot."""
        weight = (probability * emit).unsqueeze(-1)
        average.history.lerp_(values.float(), weight)
        return average.history.to(values.dtype)

    return anchor.history, clock.graph.step(clock.history), emit, advance


def _anchor(vectors, states, step):
    """Sample 0, 4, 8, …; in a decode graph retain the last completed anchor."""
    if step is None:
        anchors = vectors[:, ::4]
        if states is not None:
            next(states).history = anchors[:, -1:].clone()
        return anchors, None, None, lambda x: x.repeat_interleave(4, dim=1)[:, :vectors.size(1)]
    cache = next(states)
    cache.history.copy_(torch.where(step.position % 4 == 0, vectors, cache.history))
    return cache.history, cache.graph.step(step.position // 4), None, lambda x: x


class HierarchyModel(LanguageModel):
    """Route the latest available coarse state back to each finer position."""

    def __init__(self, vocab_size: int, config: HierarchyConfig):
        super().__init__(vocab_size, config)
        self.to_phrase = nn.LayerNorm(config.embedding_dim)
        self.to_token = nn.LayerNorm(config.embedding_dim)
        self.future = (None if config.future_objective == 'none' else
                       FutureTargets(config.embedding_dim, config.future_objective))
        self.routed = isinstance(config, RoutedConfig)
        if self.routed:
            self.phrase_router = Router(config.embedding_dim)
            self.concept_router = Router(config.embedding_dim)
            self.ratio_weight = config.ratio_weight

    def _levels(self, vectors, states=None, step=None):
        """Return token, phrase and concept states, never reading a future group."""
        first, conv, last, down, loop, up, *decoder = self.blocks
        for block in (first, conv, last):
            vectors = _apply_block(block, vectors, states, step)
        phrases, phrase_step, phrase_route, to_tokens = (
            _routed(self.phrase_router, vectors, states, step, None) if self.routed
            else _anchor(vectors, states, step))
        phrases = _apply_block(down, phrases, states, phrase_step)
        anchors, concept_step, concept_route, to_phrases = (
            _routed(self.concept_router, phrases, states, phrase_step, phrase_route) if self.routed
            else _anchor(phrases, states, phrase_step))
        concepts = loop._run_passes(anchors, states, concept_step)

        # The skips carry all intervening tokens, including an unfinished group.
        phrases = _apply_block(up, phrases + to_phrases(self.to_phrase(concepts)), states, phrase_step)
        if isinstance(decoder[0], LoopBlock):
            phrases = decoder[0]._run_passes(phrases, states, phrase_step)
            decoder = decoder[1:]
        vectors = vectors + to_tokens(self.to_token(phrases))
        for block in decoder:
            if isinstance(block, LoopBlock):
                vectors = block._run_passes(vectors, states, step)
            else:
                vectors = _apply_block(block, vectors, states, step)
        return vectors, phrases, concepts, phrase_route, concept_route

    def hidden(self, token_ids):
        """Use only the token states for validation and inference."""
        return self._levels(self.embeddings(token_ids))[0]

    def supervised(self, token_ids, targets, eod):
        """Attach future labels only after computing the full causal forward pass."""
        hidden, phrases, concepts, lower, upper = self._levels(self.embeddings(token_ids))
        weight = self.embeddings.token_embedding.weight
        if not self.routed:
            return hidden, self.future(phrases, concepts, targets, weight, eod)

        # Future windows start at the selected token, not at the anchor's compacted index.
        phrase_positions = lower.indices.masked_fill(~lower.valid, -1)
        concept_positions = lower.indices.gather(1, upper.indices).masked_fill(~upper.valid, -1)
        future = self.future(phrases, concepts, targets, weight, eod, phrase_positions, concept_positions)
        return hidden, future + self.ratio_weight * (lower.ratio_loss + upper.ratio_loss)

    def _forward_cached_blocks(self, vectors, states, step):
        """Use one cache clock per scale in the existing CUDA decode graph."""
        hidden = self._levels(vectors, states, step)[0]
        return self.logits(hidden[:, -1])
