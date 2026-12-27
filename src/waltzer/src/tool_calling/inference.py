"""Sample one Waltzer assistant turn on CUDA. Callers own the history and any tool results."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch
from model_tokenizer import Tokenizer
from shared.decoding import GraphDecode, Sampling, repetition_mask
from shared.model import LanguageModel
from shared.precision import amp_dtype

from .framing import format_prefix, spaced_case
from .tool_base import load_assistant
from .turn import Turn


@dataclass(frozen=True)
class ReplySettings(Sampling):
    """Optional request limit covers thinking, the answer or proposal and the stop token."""

    max_new_tokens: int | None = None
    phrase_penalty: float = 4.0
    seed: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_new_tokens is not None and (type(self.max_new_tokens) is not int or self.max_new_tokens < 1):
            raise ValueError("Max new tokens must be a positive integer.")
        if not isfinite(self.phrase_penalty) or self.phrase_penalty < 0:
            raise ValueError("Phrase penalty must be finite and non-negative.")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**64):
            raise ValueError("Seed must be an unsigned 64-bit integer.")


# Each row describes the next phase for a byte piece, then for each control ID.
_OPEN, _PLAN, _AFTER_PLAN, _TEXT, _CALL = range(5)


def _transitions(tokenizer: Tokenizer, tools: bool, device: torch.device) -> torch.Tensor:
    """Limit control tokens to legal positions without forcing a plan, answer, call or stop."""
    ids = tokenizer.control_token_ids
    rules = [[_TEXT] + [-1] * len(ids) for _ in range(5)]

    def allow(phase: int, marker: str, destination: int) -> None:
        """Leave unrelated controls, including every reserved row, forbidden."""
        rules[phase][1 + ids[marker] - len(tokenizer.vocabulary)] = destination

    allow(_TEXT, "<END_OF_DOCUMENT>", _TEXT)
    if "<THINK>" in ids:
        allow(_OPEN, "<THINK>", _PLAN)
        rules[_PLAN][0] = _PLAN
        allow(_PLAN, "<END_THINK>", _AFTER_PLAN)
    if tools:
        allow(_OPEN, "<TOOL_CALL>", _CALL)
        allow(_AFTER_PLAN, "<TOOL_CALL>", _CALL)
        rules[_CALL][0] = _CALL
        allow(_CALL, "<DELIMETER>", _CALL)
        allow(_CALL, "<EXECUTE>", _CALL)
    return torch.tensor(rules, device=device)


def _recent_replies(prefix: list[int], tokenizer: Tokenizer, device: torch.device) -> torch.Tensor:
    """Keep only assistant text. A separator prevents phrases spanning distinct replies."""
    history = deque(maxlen=256)
    assistant = tokenizer.control_token_ids["<ASSISTANT>"]
    in_reply = False
    for token in prefix:
        if token not in tokenizer.vocabulary:
            in_reply = token == assistant
            if in_reply:
                history.append(-1)
        elif in_reply:
            history.append(token)
    return torch.tensor([-1] * (256 - len(history)) + list(history), device=device)


class _TurnPolicy:
    """Track valid controls and repeated phrases on device, including during CUDA graph replay."""

    def __init__(self, rules: torch.Tensor, eligible: torch.Tensor, tokenizer: Tokenizer,
                 prefix: list[int], penalty: float) -> None:
        self.rules = rules
        self.row = rules[:1].clone()
        self.ordinary = len(tokenizer.vocabulary)
        self.eligible = eligible
        self.penalty = penalty
        self.history = _recent_replies(prefix, tokenizer, rules.device) if penalty else None

    def __call__(self, scores: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
        """Mask before top-k. Only ordinary answer text participates in repetition penalties."""
        if previous is not None:
            # All byte tokens share column zero. Keep row storage stable across replays.
            column = (previous - self.ordinary + 1).clamp_min_(0)
            phase = self.row.gather(1, column).view(1).clamp_min_(0)
            self.row.copy_(self.rules.index_select(0, phase))
        scores[:, self.ordinary:].masked_fill_(self.row[:, 1:] < 0, -torch.inf)
        public = self.row[:, 0] == _TEXT
        if self.history is not None and previous is not None:
            token = previous.view(1)
            piece = torch.where(public & (token < self.ordinary), token, -1)
            self.history.copy_(torch.cat((self.history[1:], piece)))
            self._discourage_phrases(scores[0], self.history)
        return public

    def _discourage_phrases(self, scores: torch.Tensor, history: torch.Tensor) -> None:
        """Subtract a logit cost per earlier occurrence of the proposed four-token phrase."""
        phrases = history.unfold(0, 4, 1)
        tail = history[-3:]
        following = phrases[:, 3]
        ids = following.clamp_min(0)
        matches = (phrases[:, :3] == tail).all(1) & (tail >= 0).all()
        matches &= (following >= 0) & self.eligible.index_select(0, ids)
        scores.scatter_add_(0, ids, matches.float().mul_(-self.penalty))


class Assistant:
    """Sample from the current weights with a fresh cache and random stream per turn."""

    def __init__(self, model: LanguageModel, tokenizer: Tokenizer, *, spaced: bool = False) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.spaced = spaced or "<THINK>" in tokenizer.control_token_ids
        self.device = model.embeddings.token_embedding.weight.device
        self.eligible = repetition_mask(tokenizer, self.device)
        self.rules = {tools: _transitions(tokenizer, tools, self.device) for tools in (False, True)}

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, *, spaced: bool = False) -> "Assistant":
        """Load a local assistant snapshot alongside its matching lab's base and tokenizer."""
        model, tokenizer = load_assistant(checkpoint.parent.parent, checkpoint)
        model.fuse_qkv_for_inference()
        return cls(model, tokenizer, spaced=spaced)

    @torch.inference_mode()
    def reply(self, messages: list[dict], *, tools: list[dict] | None = None,
              settings: ReplySettings = ReplySettings()) -> dict:
        """Return a complete assistant message, inert proposal or error. Never mutate the request."""
        menu = tools if tools is not None else []
        request = {"tools": menu, "messages": messages}
        prefix = format_prefix(self.tokenizer, spaced_case(request) if self.spaced else request)
        turn = self.sample_turn(prefix, menu, settings)
        response = turn.response
        assert response is not None
        if not turn.planning and not turn.visible_start:
            return response
        # Keep scoring responses unchanged and expose only length and completion on errors.
        end = None if turn.planning else turn.visible_start - 1
        thinking = self.tokenizer.decode(turn.tokens[1:end])
        if "error" in response:
            return {**response, "thinking_complete": not turn.planning,
                    "thinking_tokens_reencoded": len(self.tokenizer.encode(thinking))}
        return {**response, "thinking": thinking}

    @torch.inference_mode()
    def sample_turn(self, prefix: list[int], menu: list[dict], settings: ReplySettings) -> Turn:
        """Sample after an encoded assistant marker, retaining every sampled ID even on failure."""
        # Prefill scores the first new token; only its successors consume more cache slots.
        budget = self.model.embeddings.context_length + 1 - len(prefix)
        if settings.max_new_tokens is not None:
            budget = min(budget, settings.max_new_tokens)
        if budget < 1:
            raise ValueError("No room to generate in this context")
        generator = torch.Generator(device=self.device)
        if settings.seed is None:
            generator.seed()
        else:
            generator.manual_seed(settings.seed)

        policy = _TurnPolicy(self.rules[bool(menu)], self.eligible, self.tokenizer, prefix, settings.phrase_penalty)
        ids = torch.tensor([prefix], device=self.device)
        decoder = GraphDecode(self.model, ids, eligible=self.eligible, autocast_dtype=amp_dtype(),
                              sampling=settings, generator=generator, policy=policy)
        turn = Turn(self.tokenizer, menu, spaced=self.spaced)
        stops = {turn.controls["<END_OF_DOCUMENT>"], turn.controls["<EXECUTE>"]}
        for token in decoder.tokens(budget, stops):
            turn.accept(token)
            if turn.response is not None:
                break
        if turn.response is None:
            turn.fail("incomplete turn at token limit")
        return turn
