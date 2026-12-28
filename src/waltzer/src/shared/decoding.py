"""Single-sequence CUDA decoding for previews, releases and assistant turns."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from math import isfinite

import torch
from model_tokenizer.tokenizer import Tokenizer

from .model import DecodeCache, LanguageModel

_LOOKBACK = 128


@dataclass(frozen=True)
class Sampling:
    """Filter adjusted FP32 scores before drawing one token. Zero temperature selects the best score."""

    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.15
    copy_weight: float = field(default=100.0, kw_only=True)

    def __post_init__(self) -> None:
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Temperature must be finite and non-negative.")
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("Top-k must be a positive integer.")
        if not 0 < self.top_p <= 1:
            raise ValueError("Top-p must be in (0, 1].")
        if not isfinite(self.repetition_penalty) or self.repetition_penalty < 1:
            raise ValueError("Repetition penalty must be finite and at least 1.")
        if not isfinite(self.copy_weight) or self.copy_weight < 0:
            raise ValueError("Copy weight must be finite and non-negative.")

    def draw(self, scores: torch.Tensor, generator: torch.Generator, out: torch.Tensor) -> None:
        """Write one ID per row; keep the token that crosses the nucleus threshold."""
        if self.temperature == 0:
            torch.argmax(scores, dim=-1, keepdim=True, out=out)
            return
        scores, ids = scores.topk(min(self.top_k, scores.size(-1)), dim=-1)
        weights = scores.div_(self.temperature).softmax(dim=-1)
        if self.top_p < 1:
            weights[..., 1:].masked_fill_(weights[..., :-1].cumsum(dim=-1) >= self.top_p, 0.0)
        choice = torch.multinomial(weights, 1, generator=generator)
        torch.gather(ids, -1, choice, out=out)


def repetition_mask(tokenizer: Tokenizer, device: torch.device) -> torch.Tensor:
    """Only non-whitespace byte pieces can be penalized. Controls follow the byte vocabulary."""
    eligible = [False] * tokenizer.vocab_size
    for token, piece in tokenizer.vocabulary.items():
        eligible[token] = not piece.decode("utf-8", errors="replace").isspace()
    return torch.tensor(eligible, dtype=torch.bool, device=device)


# Edit scores in place using the previous draw (None on prefill). Return a CUDA
# bool indicating whether the next token belongs to the public repetition history.
type TokenPolicy = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


class GraphDecode:
    """Decode one sequence while model weights remain fixed."""

    def __init__(self, model: LanguageModel, ids: torch.Tensor, *, eligible: torch.Tensor,
                 autocast_dtype: torch.dtype | None, sampling: Sampling, generator: torch.Generator,
                 forbidden_token: int | None = None, first_token_mask: torch.Tensor | None = None,
                 policy: TokenPolicy | None = None) -> None:
        self.model = model
        self.cache = DecodeCache(copy_scale=sampling.copy_weight / 100)
        self.autocast_dtype = autocast_dtype
        self.sampling = sampling
        self.policy = policy
        self.eligible = eligible
        self.generator = generator
        self.forbidden_token = forbidden_token
        self.token = ids.new_empty((1, 1))
        self.position = ids.new_full((1,), ids.size(1))
        self.graph = None
        self.stream = None
        with self._precision():
            logits = model.prefill(ids, self.cache)
        self.last_seen = ids.new_full((logits.size(-1),), -_LOOKBACK)
        self._sample(logits, allowed=first_token_mask)

    def _precision(self):
        """Capture casts inside the graph, never pointers into an autocast weight cache."""
        return torch.autocast("cuda", dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None,
                              cache_enabled=False)

    def _sample(self, logits: torch.Tensor, *, previous: torch.Tensor | None = None,
                allowed: torch.Tensor | None = None) -> None:
        """Keep the next input on device and flag invalid scores without a host fence."""
        scores = logits.float()
        valid = torch.isfinite(scores).all()
        if self.forbidden_token is not None:
            scores[..., self.forbidden_token] = -torch.inf
        # A partial prompt token constrains prefill only, never graph replay.
        if allowed is not None:
            scores.masked_fill_(~allowed, -torch.inf)
        seen_at = self.position
        if self.policy is not None:
            public = self.policy(scores, previous)
            seen_at = torch.where(public, self.position, -_LOOKBACK)
        if allowed is not None or self.policy is not None:
            valid &= torch.isfinite(scores).any()
        # A bad speculative step must not trigger a device assertion in multinomial.
        scores.masked_fill_(~valid, 0.0)
        penalty = self.sampling.repetition_penalty
        if penalty != 1:
            # Penalize each distinct recent ID once, regardless of sign or frequency.
            recent = self.eligible & (self.last_seen >= self.position - _LOOKBACK)
            reduced = torch.where(scores > 0, scores / penalty, scores * penalty)
            scores = torch.where(recent, reduced, scores)
        self.sampling.draw(scores, self.generator, self.token)
        if penalty != 1:
            self.last_seen.scatter_(0, self.token.view(1), seen_at)
        # Only the host result gets a sentinel; the embedding lookup always gets a valid ID.
        self.result = self.token.masked_fill(~valid, -1)

    def _step(self) -> None:
        """Consume the previous token and sample its successor in the same graph."""
        with self._precision():
            logits = self.model.forward_graph_token(self.token, self.cache, self.position)
        self.position.add_(1)
        self._sample(logits, previous=self.token)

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
