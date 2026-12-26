"""Sample bounded text continuations for training previews."""

from threading import Event

import torch
from model_tokenizer import Tokenizer

from .config import ModelConfig
from .decoding import GraphDecode, Sampling, repetition_mask
from .precision import amp_dtype

SAMPLE_INTERVAL = 500
_SAMPLE_SEED = 42
_SAMPLE_TOKENS = 128


@torch.inference_mode()
def sample_tokens(model, tokenizer: Tokenizer, prefix: list[int], terminators: set[int], config: ModelConfig,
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
    generator = torch.Generator(device=device)
    if fresh:
        generator.seed()
    else:
        generator.manual_seed(_SAMPLE_SEED)
    decode = GraphDecode(model, ids, eligible=repetition_mask(tokenizer, device), autocast_dtype=amp_dtype(),
                         sampling=Sampling(temperature=temperature), generator=generator,
                         forbidden_token=forbidden_token)
    generated = []
    for token_id in decode.tokens(budget, terminators):
        if stop_event.is_set():
            return None
        generated.append(token_id)
    return generated
