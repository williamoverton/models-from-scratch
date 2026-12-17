"""Sample bounded text continuations for training previews."""

from threading import Event

import torch

from .config import ModelConfig
from .decoding import GraphDecode, sample_next_token

SAMPLE_INTERVAL = 500
_SAMPLE_SEED = 42
_SAMPLE_TOKENS = 128


@torch.inference_mode()
def sample_tokens(model, prefix: list[int], terminators: set[int], config: ModelConfig,
                   device: torch.device, stop_event: Event, *, temperature: float, fresh: bool = False,
                   forbidden_token: int | None = None) -> list[int] | None:
    """Generate within the remaining context using an independent RNG."""
    size = len(prefix)
    budget = min(_SAMPLE_TOKENS, config.context_length - size)
    if budget <= 0:
        return []
    if stop_event.is_set():
        return None
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    decode = GraphDecode(model, ids, fp16=False)
    generator = torch.Generator(device=device)
    if fresh:
        generator.seed()
    else:
        generator.manual_seed(_SAMPLE_SEED)
    generated = []
    for index in range(budget):
        if stop_event.is_set():
            return None
        if index:
            decode.advance()
        logits = decode.logits
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite logits while generating the fixed examples.")
        if forbidden_token is not None:
            logits[..., forbidden_token] = -torch.inf
        token_id = sample_next_token(logits, temperature, generator, out=decode.token)
        generated.append(token_id)
        if token_id in terminators:
            break
    return generated
