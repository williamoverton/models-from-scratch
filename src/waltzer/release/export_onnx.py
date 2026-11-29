"""Export a local Waltzer release for portable cached ONNX inference."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from prepare import _require_new_output, _validate_tokenizer
from tool_calling.config import Config
from tool_calling.model import GatedShortConvolution, LanguageModel, LoopBlock, MultiHeadAttention, TransformerBlock


class _ExportAttention(nn.Module):
    """Use standard FP32 operations in place of CUDA or fused attention kernels."""

    def __init__(self, attention: MultiHeadAttention):
        super().__init__()
        self.qkv_weight = attention.qkv_weight
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.window = attention.window
        self.head_gate = attention.head_gate
        self.output = attention.output

    def _project(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, time, _ = vectors.shape
        qkv = F.linear(vectors, self.qkv_weight).reshape(batch, time, 3, self.num_heads, self.head_dim)
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)

    def _mix(self, vectors, queries, keys, values, distance, visible):
        scores = torch.matmul(queries, keys.transpose(-1, -2)) * self.head_dim ** -0.5
        if self.window is not None:
            visible = visible & (distance < self.window)
        probabilities = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
        mixed = torch.matmul(probabilities, values).transpose(1, 2)
        if self.head_gate is not None:
            mixed = mixed * torch.sigmoid(self.head_gate(vectors)).unsqueeze(-1)
        return self.output(mixed.flatten(2))

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        """Portable full-prefix reference, without cache or sentinel."""
        queries, keys, values = self._project(vectors)
        positions = torch.arange(vectors.shape[1], device=vectors.device)
        distance = positions[:, None] - positions[None, :]
        return self._mix(vectors, queries, keys, values, distance, distance >= 0)

    def cached(self, vectors, positions, offset, past_keys, past_values):
        queries, keys, values = self._project(vectors)
        keys = torch.cat((past_keys, keys), dim=2)
        values = torch.cat((past_values, values), dim=2)
        key_positions = torch.arange(keys.shape[2], device=vectors.device, dtype=positions.dtype)
        key_positions = key_positions + (offset - past_keys.shape[2])
        distance = positions[:, None] - key_positions[None, :]
        # The zero sentinel has position -1; local caches eventually evict it.
        visible = (key_positions >= 0) & (distance >= 0)
        mixed = self._mix(vectors, queries, keys, values, distance, visible)
        if self.window is not None:
            history = self.window - 1
            keys = keys[:, :, -history:, :]
            values = values[:, :, -history:, :]
        return mixed, keys, values


class _ExportRMSNorm(nn.Module):
    """Spell out RMSNorm using operators available in ONNX opset 18."""

    def __init__(self, norm: nn.RMSNorm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        inverse_rms = torch.rsqrt(vectors.square().mean(dim=-1, keepdim=True) + self.eps)
        return (vectors * inverse_rms) * self.weight


@dataclass(frozen=True)
class _CacheSlot:
    name: str
    shape: tuple[int, ...]
    history_limit: int | None = None

    @property
    def input(self) -> str:
        return f"cache_{self.name}"

    @property
    def output(self) -> str:
        return f"present_{self.name}"

    @property
    def is_attention(self) -> bool:
        return len(self.shape) == 4


def _apply_convolution(mixer: GatedShortConvolution, vectors: torch.Tensor, past: torch.Tensor):
    input_gate, values, output_gate = mixer.input_projection(vectors).chunk(3, dim=-1)
    gated = torch.cat((past, (input_gate * values).transpose(1, 2)), dim=-1)
    mixed = mixer.convolution(gated).transpose(1, 2)
    return mixer.output_projection(output_gate * mixed), gated[:, :, -(mixer.kernel_size - 1):]


class _CachedModel(nn.Module):
    """Apply canonical blocks to the new tokens, with independent state for each pass."""

    def __init__(self, model: LanguageModel):
        super().__init__()
        self.model = model
        slots = []
        application = 0
        for blocks, passes, _ in self._groups():
            for _ in range(passes):
                for block in blocks:
                    if not isinstance(block, TransformerBlock):
                        continue
                    mixer = block.mixer
                    if isinstance(mixer, _ExportAttention) and mixer.window != 1:
                        shape = (1, mixer.num_heads, 1, mixer.head_dim)
                        history_limit = None if mixer.window is None else mixer.window - 1
                        slots.extend(_CacheSlot(f"{application}_{kind}", shape, history_limit)
                                     for kind in ("key", "value"))
                    elif isinstance(mixer, GatedShortConvolution) and mixer.kernel_size > 1:
                        slots.append(_CacheSlot(f"{application}_conv",
                                                (1, mixer.convolution.in_channels, mixer.kernel_size - 1)))
                    application += 1
        self.cache_slots = tuple(slots)

    def _groups(self):
        for block in self.model.blocks:
            if isinstance(block, LoopBlock):
                yield block.core, block.passes, block.reentry_norm
            else:
                yield (block,), 1, None

    def initial_cache(self) -> tuple[torch.Tensor, ...]:
        return tuple(torch.zeros(slot.shape, dtype=torch.float32) for slot in self.cache_slots)

    def forward(self, token_ids: torch.Tensor, position_offset: torch.Tensor, *cache: torch.Tensor):
        positions = torch.arange(token_ids.shape[1], device=token_ids.device, dtype=torch.int32) + position_offset
        embeddings = self.model.embeddings
        vectors = embeddings.token_embedding(token_ids) + embeddings.position_embedding(positions)
        past = iter(cache)
        present = []
        for blocks, passes, reentry_norm in self._groups():
            source = vectors
            for pass_index in range(passes):
                if pass_index:
                    vectors = reentry_norm(vectors + source)
                for block in blocks:
                    if not isinstance(block, TransformerBlock):
                        vectors = block(vectors)
                        continue
                    mixer = block.mixer
                    if isinstance(mixer, _ExportAttention) and mixer.window != 1:
                        mixed, keys, values = mixer.cached(block.attention_norm(vectors), positions, position_offset,
                                                           next(past), next(past))
                        present.extend((keys, values))
                    elif isinstance(mixer, GatedShortConvolution) and mixer.kernel_size > 1:
                        mixed, history = _apply_convolution(mixer, block.attention_norm(vectors), next(past))
                        present.append(history)
                    else:
                        vectors = block(vectors)
                        continue
                    vectors = vectors + block.post_mixer_norm(mixed.float())
                    features = block.feed_forward(block.feed_forward_norm(vectors))
                    vectors = vectors + block.post_feed_forward_norm(features.float())
        logits = self.model.prediction(self.model.final_norm(vectors[:, -1, :]))
        return logits, *present


def _load_model(release_dir: Path, manifest: dict) -> _CachedModel:
    """Assign the release's actual CPU FP32 weights to the canonical architecture."""
    settings = Config.from_mapping(manifest["model_settings"])
    weights = load_file(str(release_dir / "model.safetensors"), device="cpu")
    for name, tensor in weights.items():
        if tensor.dtype != torch.float32:
            raise ValueError(f"Expected FP32 weights; {name} has dtype {tensor.dtype}.")
    with torch.device("meta"):
        model = LanguageModel(manifest["vocab_size"], settings)
    model.load_state_dict(weights, assign=True)
    del weights
    model.fuse_qkv_for_inference()
    for name, module in list(model.named_modules()):
        if isinstance(module, MultiHeadAttention):
            model.set_submodule(name, _ExportAttention(module))
        elif isinstance(module, nn.RMSNorm):
            model.set_submodule(name, _ExportRMSNorm(module))
    return _CachedModel(model).eval()


def _store_half_weights(path: Path) -> None:
    """Store weights in FP16 but cast to FP32 before any original graph operation."""
    model = onnx.load_model(path)
    casts = []
    for index, weight in enumerate(model.graph.initializer):
        if weight.data_type != TensorProto.FLOAT:
            continue
        name = weight.name
        stored_name = f"{name}.fp16"
        half = numpy_helper.to_array(weight).astype(np.float16)
        model.graph.initializer[index].CopyFrom(numpy_helper.from_array(half, name=stored_name))
        casts.append(helper.make_node("Cast", [stored_name], [name], to=TensorProto.FLOAT))
    # Cast producers must precede all their original consumers in the graph.
    for node in reversed(casts):
        model.graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save_model(model, path)


def _character_classes() -> list[list[int]]:
    """Coalesce inclusive ranges using the canonical pretokenizer's Python predicates."""
    ranges: list[list[int]] = []
    for point in range(sys.maxunicode + 1):
        character = chr(point)
        kind = (1 if character.isnumeric() else 2 if character.isalnum() else 3 if character.isspace() else 0)
        if kind:
            if ranges and ranges[-1][1] == point - 1 and ranges[-1][2] == kind:
                ranges[-1][1] = point
            else:
                ranges.append([point, point, kind])
    return ranges


@torch.no_grad()
def _verify(path: Path, model: _CachedModel, context_length: int, vocab_size: int) -> None:
    """Compare full FP32 reference logits with ORT prefill and cached decoding."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = torch.Generator(device="cpu").manual_seed(0)
    slots = model.cache_slots
    initial = [tensor.numpy() for tensor in model.initial_cache()]
    outputs = ["logits", *(slot.output for slot in slots)]
    # Start just before each local window fills, and decode up to the context limit.
    lengths = {1, max(1, context_length - 2)}
    lengths.update(slot.history_limit for slot in slots if slot.history_limit is not None)
    for prefill in sorted(length for length in lengths if length <= context_length):
        length = min(prefill + 2, context_length)
        token_ids = torch.randint(vocab_size, (1, length), dtype=torch.int32, generator=rng)
        # Causal full-prefix logits at all tested positions need only one FP32 run.
        expected = model.model(token_ids).numpy()
        cache = initial
        offset = 0
        for end in range(prefill, length + 1):
            feeds = {
                "token_ids": token_ids[:, offset:end].numpy(),
                "position_offset": np.array([offset], dtype=np.int32),
                **{slot.input: tensor for slot, tensor in zip(slots, cache)},
            }
            actual, *present = session.run(outputs, feeds)
            if actual.shape != (1, vocab_size) or actual.dtype != np.float32 or not np.isfinite(actual).all():
                raise ValueError(f"Expected finite FP32 logits of shape (1, {vocab_size}) at length {end}.")
            for slot, tensor, previous in zip(slots, present, cache):
                shape = slot.shape
                if slot.is_attention:
                    history = previous.shape[2] + end - offset
                    if slot.history_limit is not None:
                        history = min(history, slot.history_limit)
                    shape = (*shape[:2], history, shape[3])
                if tensor.shape != shape or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
                    raise ValueError(f"Expected finite FP32 {slot.output} of shape {shape} at length {end}.")
            reference = expected[:, end - 1, :]
            # Half-precision storage rounds the weights, not the computations or cache.
            mode = "prefill" if offset == 0 else "decode"
            np.testing.assert_allclose(actual, reference, rtol=0.01, atol=0.05, equal_nan=False,
                                       err_msg=f"ONNX CPU {mode} parity at length {end}")
            print(f"Verified {mode} at length {end}: max logit error {np.max(np.abs(actual - reference)):.6g}")
            offset, cache = end, present


@torch.no_grad()
def _export(release_dir: Path, output: Path, *, verify: bool) -> None:
    """Publish the model, tokenizer, and browser manifest together on success."""
    _require_new_output(output)
    manifest = json.loads((release_dir / "config.json").read_text(encoding="utf-8"))
    context_length = manifest["model_settings"]["context_length"]
    vocab_size = manifest["vocab_size"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        tokenizer = staging / "tokenizer.json"
        copyfile(release_dir / "tokenizer.json", tokenizer)
        _validate_tokenizer(tokenizer, manifest)
        model = _load_model(release_dir, manifest)
        path = staging / "model.onnx"
        example = torch.zeros((1, min(17, context_length)), device="cpu", dtype=torch.int32)
        offset = torch.zeros(1, dtype=torch.int32)
        slots = model.cache_slots
        dynamic_axes = {"token_ids": {1: "time"}}
        for slot in slots:
            if slot.is_attention:
                dynamic_axes[slot.input] = {2: f"{slot.input}_length"}
                dynamic_axes[slot.output] = {2: f"{slot.output}_length"}
        torch.onnx.export(
            model, (example, offset, *model.initial_cache()), str(path), dynamo=False, opset_version=18,
            input_names=["token_ids", "position_offset", *(slot.input for slot in slots)],
            output_names=["logits", *(slot.output for slot in slots)],
            dynamic_axes=dynamic_axes,
        )
        _store_half_weights(path)
        if verify:
            _verify(path, model, context_length, vocab_size)
        (staging / "model.json").write_text(json.dumps({
            "contextLength": context_length,
            "vocabSize": vocab_size,
            "eodTokenId": manifest["eod_token_id"],
            "bytes": path.stat().st_size,
            "characterClasses": _character_classes(),
            "cache": [{"input": slot.input, "output": slot.output, "shape": slot.shape} for slot in slots],
        }, separators=(",", ":")) + "\n", encoding="utf-8")
        _require_new_output(output)
        staging.rename(output)


def main() -> None:
    """Read the existing release path and a new output directory from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="local FP32 release bundle")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--verify", action="store_true", help="compare ONNX Runtime CPU logits with PyTorch FP32")
    args = parser.parse_args()
    _export(args.release, args.output, verify=args.verify)


if __name__ == "__main__":
    main()
