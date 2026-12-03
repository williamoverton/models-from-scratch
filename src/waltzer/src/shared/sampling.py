"""Sample bounded text continuations for training previews."""

from threading import Event

import torch

from .config import ModelConfig
from .precision import autocast

SAMPLE_INTERVAL = 500
_SAMPLE_SEED = 42
_SAMPLE_TOKENS = 128


def sample_tokens(model, prefix: list[int], terminators: set[int], config: ModelConfig,
                   device: torch.device, stop_event: Event, *, temperature: float, fresh: bool = False,
                   forbidden_token: int | None = None) -> list[int] | None:
    """Generate within the remaining context using an independent RNG."""
    size = len(prefix)
    budget = min(_SAMPLE_TOKENS, config.context_length - size)
    if budget <= 0:
        return []
    ids = torch.empty((1, size + budget), dtype=torch.long, device=device)
    ids[0, :size] = torch.as_tensor(prefix, dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    if fresh:
        generator.seed()
    else:
        generator.manual_seed(_SAMPLE_SEED)
    generated = []
    for position in range(size, size + budget):
        if stop_event.is_set():
            return None
        with autocast():
            logits = model(ids[:, :position], last_token_only=True).float()
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite logits while generating the fixed examples.")
        if forbidden_token is not None:
            logits[..., forbidden_token] = -torch.inf
        probabilities = torch.softmax(logits / temperature, dim=-1)
        token = torch.multinomial(probabilities, 1, generator=generator)
        token_id = token.item()
        generated.append(token_id)
        if token_id in terminators:
            break
        ids[:, position:position + 1] = token
    return generated
