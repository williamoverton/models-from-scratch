"""Continue a text prompt using the released Waltzer weights and tokenizer."""

import argparse
import codecs
from collections.abc import Iterator
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from model_tokenizer.tokenizer import Tokenizer
from quantization import INT8_FORMAT, prepare_int8_model
from safetensors import safe_open
import torch
from waltzer.config import BlockSpec, Config, Loop
from waltzer.model import DecodeCache, LanguageModel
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



class _GraphDecode:
    """Replay one fixed-shape FP16 decode step against a prefilled cache."""

    def __init__(self, model: LanguageModel, cache: DecodeCache,
                 token: torch.Tensor, position: int) -> None:
        device = token.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # Warm up CUDA libraries without advancing the real sequence.
        with torch.cuda.stream(stream):
            scratch = DecodeCache(graph=True)
            model.forward_cached(token, scratch)
            warm_position = torch.ones(1, dtype=torch.long, device=device)
            for _ in range(3):
                model.forward_graph_token(token, scratch, warm_position)
        torch.cuda.current_stream(device).wait_stream(stream)

        self.token = torch.empty_like(token)
        self.position = torch.full((1,), position, dtype=torch.long, device=device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.logits = model.forward_graph_token(self.token, cache, self.position)
            self.position.add_(1)

    def __call__(self, token: torch.Tensor) -> torch.Tensor:
        """Copy the newest token into the captured input and replay."""
        self.token.copy_(token)
        self.graph.replay()
        return self.logits


@torch.inference_mode()
def _sample_tokens(model: LanguageModel, prefix: list[int], budget: int, eod: int,
                   temperature: float, seed: int | None, device: torch.device, *,
                   fp16: bool) -> Iterator[int]:
    """Yield one sampled token at a time until end-of-document or the budget."""
    ids = torch.empty((1, len(prefix) + budget), dtype=torch.long, device=device)
    ids[0, :len(prefix)] = torch.tensor(prefix, dtype=torch.long, device=device)
    rng = torch.Generator(device=device)
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    cache = DecodeCache(graph=True) if fp16 else None
    replay = None
    for position in range(len(prefix), ids.shape[1]):
        if cache is None:
            with autocast():
                logits = model(ids[:, :position], last_token_only=True)
        elif position == len(prefix):
            logits = model.forward_cached(ids[:, :position], cache)
        else:
            newest = ids[:, position - 1:position]
            if replay is None:
                replay = _GraphDecode(model, cache, newest, position - 1)
            logits = replay(newest)
        probabilities = torch.softmax(logits.float() / temperature, dim=-1)
        token = torch.multinomial(probabilities, 1, generator=rng)
        token_id = token.item()
        if token_id == eod:
            break
        ids[:, position:position + 1] = token
        yield token_id


def main() -> None:
    """Load the sibling release files and stream a text continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, help="cap generation (default: fill remaining context)")
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--seed", type=int, help="set a repeatable sampling seed (default: random)")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature must be positive and finite")
    if not torch.cuda.is_available():
        parser.error("Waltzer inference requires CUDA and a compatible FlashAttention build")

    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config = _model_config(manifest["model_settings"])
    tokenizer = Tokenizer.load(root / "tokenizer.json")
    prefix = tokenizer.encode(args.prompt)
    if not 0 < len(prefix) < config.context_length:
        parser.error(f"prompt must encode to 1–{config.context_length - 1} tokens")
    budget = config.context_length - len(prefix)
    if args.max_new_tokens is not None:
        budget = min(budget, args.max_new_tokens)

    device = torch.device("cuda", torch.cuda.current_device())
    with safe_open(str(root / "model.safetensors"), framework="pt", device=device.index) as archive:
        weight_format = (archive.metadata() or {}).get("weight_format")
        with torch.device("meta"):
            model = LanguageModel(manifest["vocab_size"], config)
            if weight_format == INT8_FORMAT:
                prepare_int8_model(model)
            elif weight_format is not None:
                raise ValueError(f"Unsupported weight format: {weight_format}")
        model.load_state_dict({key: archive.get_tensor(key) for key in archive.keys()}, assign=True)
    model.eval()
    if weight_format is None:
        model.fuse_qkv_for_inference()
    fp16 = weight_format is None and model.embeddings.token_embedding.weight.dtype == torch.float16
    print(args.prompt, end="", flush=True)
    # Byte-level tokens can split a UTF-8 character across several samples.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    torch.cuda.synchronize(device)
    started = perf_counter()
    generated = 0
    for token in _sample_tokens(model, prefix, budget, manifest["eod_token_id"],
                                args.temperature, args.seed, device, fp16=fp16):
        generated += 1
        chunk = tokenizer.vocabulary.get(token)  # Reserved control tokens are not displayed.
        if chunk is not None:
            text = decoder.decode(chunk)
            if text:
                print(text, end="", flush=True)
    print(decoder.decode(b"", final=True), flush=True)
    print(f"{generated / (perf_counter() - started):.1f} tok/s", file=sys.stderr)


if __name__ == "__main__":
    main()
