"""Generate read-only tool-calling previews."""

from threading import Event

from model_tokenizer import Tokenizer
from model_training.progress import TextGenerationExample, TextGenerationPreview
import torch

from shared.config import ModelConfig
from shared.sampling import sample_tokens

from .framing import format_prefix, format_prompt

_SAMPLE = {
    "tools": [{
        "name": "lookup_api_endpoint",
        "description": "Look up a resource endpoint in the sample API registry.",
        "parameters": ["resource_name"],
    }],
    "messages": [
        {"role": "user", "content": "Look up the endpoint for the orders resource in the sample API."},
        {"role": "assistant", "tool_call": {"name": "lookup_api_endpoint", "arguments": ["orders"]}},
        {"role": "tool", "content": "orders: /v1/orders"},
    ],
}


@torch.no_grad()
def create_preview(model, tokenizer: Tokenizer, config: ModelConfig, device: torch.device,
                   step: int, stop_event: Event, *, temperature: float) -> TextGenerationPreview | None:
    """Publish both continuations together; the answer uses only the reference prefix."""
    if stop_event.is_set():
        return None
    prompt = format_prompt(tokenizer, _SAMPLE["messages"][0]["content"], _SAMPLE["tools"])
    reference = format_prefix(tokenizer, _SAMPLE)
    controls = tokenizer.control_token_ids
    terminators = {controls["<EXECUTE>"], controls["<END_OF_DOCUMENT>"]}
    was_training = model.training
    model.eval()
    try:
        examples = []
        for label, prefix in (
            ("Generated tool call", prompt),
            ("Generated answer from supplied reference result", reference),
        ):
            if stop_event.is_set():
                return None
            generated = sample_tokens(model, prefix, terminators, config, device, stop_event,
                                      temperature=temperature, forbidden_token=controls["<ASSISTANT>"])
            if generated is None or stop_event.is_set():
                return None
            context = tokenizer.decode(prefix)
            completion = (tokenizer.decode(generated) if generated
                          else "No room to generate within this bundle's context limit.")
            examples.append(TextGenerationExample(label, context, completion))
        if stop_event.is_set():
            return None
        return TextGenerationPreview(step, tuple(examples))
    finally:
        model.train(was_training)
