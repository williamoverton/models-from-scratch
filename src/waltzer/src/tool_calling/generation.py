"""Generate read-only tool-calling previews."""

from threading import Event

from model_tokenizer import Tokenizer
from model_training.progress import TextGenerationExample, TextGenerationPreview
import torch

from shared.config import ModelConfig
from shared.sampling import sample_tokens

from .framing import format_prefix, format_prompt

_SAMPLE = {
    "tools": [
        {
            "name": "quote_waltzer_fare",
            "description": "Quote the price of Waltzer ride tickets without selling them.",
            "parameters": ["quantity"],
        },
        {
            "name": "sell_waltzer_tickets",
            "description": "Record a cash sale and issue Waltzer ride tickets in the simulated booth.",
            "parameters": ["quantity", "cash_tendered"],
        },
        {
            "name": "read_waltzer_hours",
            "description": "Look up the Waltzer ride's opening hours for a given day.",
            "parameters": ["day"],
        },
    ],
    "messages": [
        {"role": "user", "content": "Three tickets for the Waltzer, please. Here's £20 cash."},
        {"role": "assistant", "tool_call": {"name": "sell_waltzer_tickets", "arguments": ["3", "20.00"]}},
        {"role": "tool", "content": "Issued 3 Waltzer tickets at £4.50 each. Total: £13.50. Cash change: £6.50."},
    ],
}


@torch.no_grad()
def create_preview(model, tokenizer: Tokenizer, config: ModelConfig, device: torch.device,
                   step: int, stop_event: Event, *, temperature: float) -> TextGenerationPreview | None:
    """Publish both continuations together; the answer uses only the reference prefix."""
    if stop_event.is_set():
        return None
    user, supplied_call, result = _SAMPLE["messages"]
    prompt = format_prompt(tokenizer, user["content"], _SAMPLE["tools"])
    reference = format_prefix(tokenizer, _SAMPLE)
    call = supplied_call["tool_call"]
    arguments = ", ".join(call["arguments"])
    controls = tokenizer.control_token_ids
    terminators = {controls["<EXECUTE>"], controls["<END_OF_DOCUMENT>"]}
    was_training = model.training
    model.eval()
    try:
        examples = []
        # Show a compact transcript without repeating the serialized tool catalog.
        for label, prefix, context in (
            ("Generated tool call", prompt, f"User: {user['content']}\n"),
            ("Generated answer from supplied reference result", reference,
             f"Reference call: {call['name']}({arguments})\nTool result: {result['content']}\n"),
        ):
            if stop_event.is_set():
                return None
            generated = sample_tokens(model, tokenizer, prefix, terminators, config, device, stop_event,
                                      temperature=temperature, forbidden_token=controls["<ASSISTANT>"])
            if generated is None or stop_event.is_set():
                return None
            completion = (tokenizer.decode(generated) if generated
                          else "No room to generate within this bundle's context limit.")
            examples.append(TextGenerationExample(label, context, completion))
        if stop_event.is_set():
            return None
        return TextGenerationPreview(step, tuple(examples))
    finally:
        model.train(was_training)
