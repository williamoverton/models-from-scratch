"""Export a local Waltzer release for portable cached ONNX inference."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import repeat
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from prepare import _character_classes, _require_new_output, _validate_tokenizer
from shared.config import ModelConfig
from shared.model import (
    CROSS_LOOP_WINDOW, ROPE_BASE, GatedShortConvolution, LanguageModel, LoopBlock, MultiHeadAttention,
    rotary,
)


@dataclass
class _ExportState:
    """Consume flat cache inputs and emit replacements in canonical block traversal order."""

    positions: torch.Tensor
    past: Iterator[torch.Tensor]
    present: list[torch.Tensor]


class _ExportAttention(nn.Module):
    """Use standard FP32 operations in place of CUDA or fused attention kernels."""

    def __init__(self, attention: MultiHeadAttention):
        super().__init__()
        self.qkv_weight = attention.qkv_weight
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.window = attention.window
        self.q_norm = attention.q_norm
        self.k_norm = attention.k_norm
        self.cross_loop_gate = attention.cross_loop_gate
        self.head_gate = attention.head_gate
        self.output = attention.output

    def window_for_pass(self, pass_index: int) -> int | None:
        return CROSS_LOOP_WINDOW if pass_index and self.cross_loop_gate is not None else self.window

    def _project(self, vectors: torch.Tensor, positions: torch.Tensor):
        batch, time, _ = vectors.shape
        qkv = F.linear(vectors, self.qkv_weight).reshape(batch, time, 3, self.num_heads, self.head_dim)
        queries, keys, values = qkv.unbind(2)
        queries, keys = rotary(self.q_norm(queries), self.k_norm(keys), positions)
        return queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)

    def _attend(self, queries, keys, values, positions, window):
        # Both histories end at the last new token, but only the global one
        # retains the initial sentinel (position -1) after the local window fills.
        key_positions = torch.arange(keys.shape[2], device=keys.device, dtype=positions.dtype)
        key_positions = key_positions + (positions[-1] + 1 - keys.shape[2])
        distance = positions[:, None] - key_positions[None, :]
        visible = (key_positions >= 0) & (distance >= 0)
        if window is not None:
            visible = visible & (distance < window)
        scores = torch.matmul(queries, keys.transpose(-1, -2)) * self.head_dim ** -0.5
        probabilities = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
        return torch.matmul(probabilities, values)

    def _mix(self, vectors, queries, keys, values, positions, memory):
        first = memory.get(self) if self.cross_loop_gate is not None else None
        if first is None:
            if self.cross_loop_gate is not None:
                memory[self] = (keys, values)
            mixed = self._attend(queries, keys, values, positions, self.window)
        else:
            local = self._attend(queries, keys, values, positions, CROSS_LOOP_WINDOW)
            original = self._attend(queries, *first, positions, None)
            gate = self.cross_loop_gate.sigmoid().view(1, -1, 1, 1)
            mixed = local + gate * (original - local)
        mixed = mixed.transpose(1, 2)
        if self.head_gate is not None:
            mixed = mixed * torch.sigmoid(self.head_gate(vectors)).unsqueeze(-1)
        return self.output(mixed.flatten(2))

    def forward(self, vectors: torch.Tensor, *, state: _ExportState | None = None, step=None, memory=None):
        if state is None:
            # The portable full-prefix reference has no cache or sentinel.
            positions = torch.arange(vectors.shape[1], device=vectors.device)
            return self._mix(vectors, *self._project(vectors, positions), positions, memory)

        queries, keys, values = self._project(vectors, state.positions)
        keys = torch.cat((next(state.past), keys), dim=2)
        values = torch.cat((next(state.past), values), dim=2)
        window = CROSS_LOOP_WINDOW if memory is not None and self in memory else self.window
        mixed = self._mix(vectors, queries, keys, values, state.positions, memory)
        if window is not None:
            history = window - 1
            keys = keys[:, :, -history:, :]
            values = values[:, :, -history:, :]
        state.present.extend((keys, values))
        return mixed


class _ExportConvolution(nn.Module):
    """Use the previous gated inputs in place of left padding during cached inference."""

    def __init__(self, mixer: GatedShortConvolution):
        super().__init__()
        self.mixer = mixer

    def forward(self, vectors: torch.Tensor, *, state: _ExportState | None = None, step=None, memory=None):
        if state is None:
            return self.mixer(vectors)
        mixer = self.mixer
        input_gate, values, output_gate = mixer.input_projection(vectors).chunk(3, dim=-1)
        gated = torch.cat((next(state.past), (input_gate * values).transpose(1, 2)), dim=-1)
        state.present.append(gated[:, :, -(mixer.kernel_size - 1):])
        mixed = mixer.convolution(gated).transpose(1, 2)
        return mixer.output_projection(output_gate * mixed)


class _ExportRMSNorm(TorchFunctionMode):
    """Lower both the block norms and the unweighted depth reads only while tracing."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.rms_norm or func is torch.rms_norm:
            return self._normalize(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))

    @staticmethod
    def _normalize(input, normalized_shape, weight=None, eps=None):
        # All Waltzer norms operate on the last dimension in FP32.
        eps = torch.finfo(torch.float32).eps if eps is None else eps
        normalized = input * torch.rsqrt(input.square().mean(dim=-1, keepdim=True) + eps)
        return normalized if weight is None else normalized * weight


@dataclass(frozen=True)
class _CacheSlot:
    name: str
    shape: tuple[int, ...]
    history_axis: int | None = None
    history_limit: int | None = None
    dtype: torch.dtype = torch.float32

    @property
    def input(self) -> str:
        return f"cache_{self.name}"

    @property
    def output(self) -> str:
        return f"present_{self.name}"


class _CachedModel(nn.Module):
    """Apply canonical blocks to the new tokens, with independent state for each pass."""

    def __init__(self, model: LanguageModel):
        super().__init__()
        self.model = model
        slots = []
        application = 0
        for layer in model.blocks:
            blocks, passes = (layer.core, layer.passes) if isinstance(layer, LoopBlock) else ((layer,), 1)
            for pass_index in range(passes):
                for block in blocks:
                    mixer = block.mixer
                    if isinstance(mixer, _ExportAttention):
                        shape = (1, mixer.num_heads, 1, mixer.head_dim)
                        window = mixer.window_for_pass(pass_index)
                        limit = None if window is None else window - 1
                        slots.extend(_CacheSlot(f"{application}_{kind}", shape, 2, limit)
                                     for kind in ("key", "value"))
                    else:
                        conv = mixer.mixer.convolution
                        slots.append(_CacheSlot(f"{application}_conv", (1, conv.in_channels, conv.kernel_size[0] - 1)))
                    application += 1
        slots.append(_CacheSlot("pointer_key", (1, 1, model.pointer.key.out_features), 1))
        slots.append(_CacheSlot("pointer_ids", (1, 1), 1, dtype=torch.int32))
        self.cache_slots = tuple(slots)

    def initial_cache(self) -> tuple[torch.Tensor, ...]:
        return tuple(torch.zeros(slot.shape, dtype=slot.dtype) for slot in self.cache_slots)

    def forward(self, token_ids: torch.Tensor, position_offset: torch.Tensor, *cache: torch.Tensor):
        positions = torch.arange(token_ids.shape[1], device=token_ids.device, dtype=torch.int32) + position_offset
        # Keep the core's residual history, pass gates and re-entry identical to full-prefix inference.
        state = _ExportState(positions, iter(cache), [])
        embedding = self.model.embeddings.token_embedding
        vectors = self.model._cached_hidden(embedding(token_ids), repeat(state), None)
        hidden = self.model.final_norm(vectors)
        pointer = self.model.pointer
        keys = torch.cat((next(state.past), pointer.key(hidden)), dim=1)
        ids = torch.cat((next(state.past), token_ids), dim=1)
        # The last query sees the entire prefix, including itself but never the initial sentinel.
        mass = pointer(hidden[:, -1:], keys[:, 1:])
        logits = self.model.prediction(hidden[:, -1], embedding.weight)
        scores = pointer.mix(logits, ids[:, 1:].long(), mass[:, 0])
        return scores, *state.present, keys, ids


def _load_model(release_dir: Path, manifest: dict) -> _CachedModel:
    """Assign the release's actual CPU FP32 weights to the canonical architecture."""
    settings = ModelConfig.from_mapping(manifest["model_settings"])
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
        elif isinstance(module, GatedShortConvolution):
            model.set_submodule(name, _ExportConvolution(module))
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
        # Force duplicate IDs across the cache boundary, including the sentinel's token value.
        token_ids[:, 0] = token_ids[:, -1] = 0
        token_ids[:, prefill - 1] = 0
        full = token_ids.long()
        expected = model.model.scores(full, model.model.hidden(full), (slice(None), slice(prefill - 1, None))).numpy()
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
            for slot, tensor, empty in zip(slots, present, initial):
                shape = list(slot.shape)
                if slot.history_axis is not None:
                    history = end + 1  # one leading masked slot until a local window fills
                    if slot.history_limit is not None:
                        history = min(history, slot.history_limit)
                    shape[slot.history_axis] = history
                if tensor.shape != tuple(shape) or tensor.dtype != empty.dtype or not np.isfinite(tensor).all():
                    raise ValueError(f"Expected finite {empty.dtype} {slot.output} of shape {shape} at length {end}.")
                if slot.name == "pointer_ids":
                    np.testing.assert_array_equal(tensor[:, 1:], token_ids[:, :end].numpy())
            reference = expected[:, end - prefill, :]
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
            if slot.history_axis is not None:
                dynamic_axes[slot.input] = {slot.history_axis: f"{slot.input}_length"}
                dynamic_axes[slot.output] = {slot.history_axis: f"{slot.output}_length"}
        with _ExportRMSNorm():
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
            "format": "waltzer-v1.1-54M-base/onnx-2",
            "contextLength": context_length,
            "positionEncoding": "rope",
            "ropeBase": ROPE_BASE,
            "qkNorm": "rmsnorm",
            "crossLoopWindow": CROSS_LOOP_WINDOW,
            "vocabSize": vocab_size,
            "eodTokenId": manifest["eod_token_id"],
            "bytes": path.stat().st_size,
            "characterClasses": _character_classes(),
            "cache": [{"input": slot.input, "output": slot.output, "shape": slot.shape,
                       "dtype": str(slot.dtype).removeprefix("torch."), "historyAxis": slot.history_axis,
                       "historyLimit": slot.history_limit} for slot in slots],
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
