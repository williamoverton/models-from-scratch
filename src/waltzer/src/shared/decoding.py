"""Single-sequence CUDA decoding for training previews and standalone releases."""

from collections.abc import Iterator, Mapping

import torch

from .model import DecodeCache, LanguageModel

_LOOKBACK = 128
_PENALTY = 1.15


def _penalize_repeats(scores: torch.Tensor, last_seen: torch.Tensor, position: torch.Tensor,
                      eligible: torch.Tensor) -> torch.Tensor:
    """Lower each recent token's logit once, regardless of sign or frequency."""
    recent = eligible & (last_seen > position - _LOOKBACK)
    reduced = torch.where(scores > 0, scores / _PENALTY, scores * _PENALTY)
    return torch.where(recent, reduced, scores)


class GraphDecode:
    """Decode one sequence while model weights remain fixed."""

    def __init__(self, model: LanguageModel, ids: torch.Tensor, *, vocabulary: Mapping[int, bytes],
                 autocast_dtype: torch.dtype | None,
                 temperature: float, generator: torch.Generator, forbidden_token: int | None = None,
                 first_token_mask: torch.Tensor | None = None) -> None:
        self.model = model
        self.cache = DecodeCache()
        self.autocast_dtype = autocast_dtype
        self.temperature = temperature
        self.generator = generator
        self.forbidden_token = forbidden_token
        self.token = ids.new_empty((1, 1))
        self.position = ids.new_full((1,), ids.size(1))
        self.graph = None
        self.stream = None
        with self._precision():
            logits = model.prefill(ids, self.cache)
        # Control IDs are outside the byte vocabulary. Do not count the prompt.
        eligible = [False] * logits.size(-1)
        for token, piece in vocabulary.items():
            eligible[token] = not piece.decode("utf-8", errors="replace").isspace()
        self.eligible = torch.tensor(eligible, dtype=torch.bool, device=ids.device)
        self.last_seen = ids.new_full((logits.size(-1),), -_LOOKBACK)
        self._sample(logits, first_token_mask)

    def _precision(self):
        """Capture casts inside the graph, never pointers into an autocast weight cache."""
        return torch.autocast("cuda", dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None,
                              cache_enabled=False)

    def _sample(self, logits: torch.Tensor, allowed: torch.Tensor | None = None) -> None:
        """Keep the next input on device and flag invalid scores without a host fence."""
        scores = logits.float()
        valid = torch.isfinite(scores).all()
        if self.forbidden_token is not None:
            scores[..., self.forbidden_token] = -torch.inf
        # A partial prompt token constrains prefill only, never graph replay.
        if allowed is not None:
            scores.masked_fill_(~allowed, -torch.inf)
            valid &= torch.isfinite(scores).any()
        # A bad speculative step must not trigger a device assertion in multinomial.
        scores.masked_fill_(~valid, 0.0)
        scores = _penalize_repeats(scores, self.last_seen, self.position, self.eligible)
        scores, ids = scores.topk(min(50, scores.size(-1)), dim=-1)
        weights = scores.div_(self.temperature).softmax(dim=-1)
        # Keep the token that crosses 95% of the top-50 probability mass.
        weights[..., 1:].masked_fill_(weights[..., :-1].cumsum(dim=-1) >= 0.95, 0.0)
        choice = torch.multinomial(weights, 1, generator=self.generator)
        torch.gather(ids, -1, choice, out=self.token)
        self.last_seen.scatter_(0, self.token.view(1), self.position)
        # Only the host result gets a sentinel; the embedding lookup always gets a valid ID.
        self.result = self.token.masked_fill(~valid, -1)

    def _step(self) -> None:
        """Consume the previous token and sample its successor in the same graph."""
        with self._precision():
            logits = self.model.forward_graph_token(self.token, self.cache, self.position)
        self.position.add_(1)
        self._sample(logits)

    def _advance(self) -> None:
        """Warm up on the first real step, then replay with fresh generator state."""
        if self.stream is None:
            current = torch.cuda.current_stream(self.token.device)
            self.stream = torch.cuda.Stream(device=self.token.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                self._step()
            current.wait_stream(self.stream)
            return
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self._step()
        self.graph.replay()

    def tokens(self, budget: int, terminators: set[int]) -> Iterator[int]:
        """Stream the first ID immediately, then read up to eight per GPU transfer."""
        batch = self.token.new_empty(8)
        produced = 0
        while produced < budget:
            count = min(8, budget - produced) if produced else 1
            for slot in range(count):
                if produced:
                    self._advance()
                batch[slot:slot + 1].copy_(self.result.view(1))
                produced += 1
            # Never expose speculative output (including errors) after a terminator.
            for token in batch[:count].tolist():
                if token == -1:
                    raise FloatingPointError("Non-finite logits during generation.")
                yield token
                if token in terminators:
                    return
