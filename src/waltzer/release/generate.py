"""Continue a text prompt using the released Waltzer weights and tokenizer."""

import argparse
import json
import math
from pathlib import Path

from model_tokenizer.tokenizer import Tokenizer
from safetensors.torch import load_file
import torch
from waltzer.config import BlockSpec, Config, Loop
from waltzer.model import LanguageModel
from waltzer.precision import autocast


def _block_spec(spec: str | list) -> BlockSpec:
    """Restore the tuple form used by local attention blocks."""
    return tuple(spec) if isinstance(spec, list) else spec


def _model_config(settings: dict) -> Config:
    """Restore the shared loop and local windows from the release config."""
    schedule = tuple(
        Loop(tuple(_block_spec(block) for block in spec["blocks"]), spec["passes"])
        if isinstance(spec, dict) else _block_spec(spec)
        for spec in settings["block_schedule"]
    )
    return Config(**(settings | {"block_schedule": schedule}))


@torch.inference_mode()
def _complete(model: LanguageModel, prefix: list[int], context_length: int, eod: int,
              max_new_tokens: int, temperature: float, seed: int, device: torch.device) -> list[int]:
    """Sample at most the remaining context, stopping at end-of-document."""
    budget = min(max_new_tokens, context_length - len(prefix))
    ids = torch.empty((1, len(prefix) + budget), dtype=torch.long, device=device)
    ids[0, :len(prefix)] = torch.tensor(prefix, dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(seed)
    generated = []
    for position in range(len(prefix), ids.shape[1]):
        with autocast():
            logits = model(ids[:, :position])[:, -1, :].float()
        probabilities = torch.softmax(logits / temperature, dim=-1)
        token = torch.multinomial(probabilities, 1, generator=rng)
        token_id = token.item()
        if token_id == eod:
            break
        generated.append(token_id)
        ids[:, position:position + 1] = token
    return generated


def main() -> None:
    """Load the sibling release files and print the prompt plus its continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("max-new-tokens and temperature must be positive; temperature must be finite")
    if not torch.cuda.is_available():
        parser.error("Waltzer inference requires CUDA and a compatible FlashAttention build")

    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config = _model_config(manifest["model_settings"])
    tokenizer = Tokenizer.load(root / "tokenizer.json")
    prefix = tokenizer.encode(args.prompt)
    if not 0 < len(prefix) < config.context_length:
        parser.error(f"prompt must encode to 1–{config.context_length - 1} tokens")

    device = torch.device("cuda", torch.cuda.current_device())
    with torch.device("meta"):
        model = LanguageModel(manifest["vocab_size"], config)
    model.load_state_dict(load_file(str(root / "model.safetensors"), device=str(device)), assign=True)
    model.eval()
    tokens = _complete(model, prefix, config.context_length, manifest["eod_token_id"],
                       args.max_new_tokens, args.temperature, args.seed, device)
    print(args.prompt + tokenizer.decode(tokens, skip_control_tokens=True))


if __name__ == "__main__":
    main()
