"""Stream a Waltzer v1.1 continuation on CUDA (8,192 tokens including the prompt)."""

import argparse
import codecs
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import torch
from model_tokenizer.tokenizer import Tokenizer
from quantization import INT8_FORMAT, prepare_int8_model
from safetensors import safe_open
from waltzer.config import ModelConfig
from waltzer.decoding import GraphDecode, Sampling, repetition_mask
from waltzer.model import LanguageModel


@torch.inference_mode()
def _sample_tokens(model: LanguageModel, tokenizer: Tokenizer, prefix: list[int], budget: int, eod: int,
                   temperature: float, seed: int | None, device: torch.device, *,
                   fp16: bool) -> Iterator[int]:
    """Yield one sampled token at a time until end-of-document or the budget."""
    if budget <= 0:
        return
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    rng = torch.Generator(device=device)
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    decode = GraphDecode(model, ids, eligible=repetition_mask(tokenizer, device),
                         autocast_dtype=None if fp16 else torch.float16,
                         sampling=Sampling(temperature=temperature), generator=rng)
    for token_id in decode.tokens(budget, {eod}):
        if token_id == eod:
            break
        yield token_id


def main() -> None:
    """Load the sibling release files and stream a text continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="prompt text (default: read from stdin)")
    parser.add_argument("--max-new-tokens", type=int, help="cap generation (default: fill remaining context)")
    parser.add_argument("--temperature", type=float, default=0.9, help="sampling temperature (default: 0.9)")
    parser.add_argument("--seed", type=int, help="set a repeatable sampling seed (default: random)")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature must be positive and finite")
    prompt = args.prompt
    if prompt is None:
        if sys.stdin.isatty():
            parser.error("provide a prompt argument or pipe a prompt into stdin")
        prompt = sys.stdin.read()
    if not torch.cuda.is_available():
        parser.error("Waltzer inference requires CUDA. Turing GPUs also need the FlashAttention fork.")

    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config = ModelConfig.from_mapping(manifest["model_settings"])
    tokenizer = Tokenizer.load(root / "tokenizer.json")
    prefix = tokenizer.encode(prompt)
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
    print(prompt, end="", flush=True)
    # Byte-level tokens can split a UTF-8 character across several samples.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    torch.cuda.synchronize(device)
    started = perf_counter()
    generated = 0
    for token in _sample_tokens(model, tokenizer, prefix, budget, manifest["eod_token_id"],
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
