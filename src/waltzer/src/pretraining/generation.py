"""Generate read-only continuations for pretraining."""

from threading import Event

from model_tokenizer import Tokenizer
from model_training.progress import TextGenerationExample, TextGenerationPreview
import torch

from shared.config import ModelConfig
from shared.sampling import sample_tokens


@torch.no_grad()
def create_pretraining_preview(model, tokenizer: Tokenizer, prompt: str, config: ModelConfig,
                               device: torch.device, step: int,
                               stop_event: Event, *, temperature: float, fresh: bool = False) -> TextGenerationPreview | None:
    """Continue an ordinary-text prompt until the document ends or the budget is used."""
    if stop_event.is_set():
        return None
    prefix = tokenizer.encode(prompt)
    terminators = {tokenizer.control_token_ids["<END_OF_DOCUMENT>"]}
    was_training = model.training
    model.eval()
    try:
        generated = sample_tokens(model, tokenizer, prefix, terminators, config, device, stop_event,
                                  temperature=temperature, fresh=fresh)
    finally:
        model.train(was_training)
    if generated is None or stop_event.is_set():
        return None
    completion = (tokenizer.decode(generated, skip_control_tokens=True)
                  if generated else "No room to generate within this bundle's context limit.")
    return TextGenerationPreview(step, (TextGenerationExample("Generated continuation", prompt, completion),))
