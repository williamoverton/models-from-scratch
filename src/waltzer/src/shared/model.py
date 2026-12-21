"""Causal convolution and attention blocks for next-token prediction."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from flash_attn import flash_attn_func

from .config import BlockReads, BlockSpec, Hourglass, Loop, ModelConfig, Parallel, Pyramid
from .slot_memory import SlotMemory


CROSS_LOOP_WINDOW = 128
ROPE_BASE = 10000.0
type _LoopMemory = dict[nn.Module, tuple[torch.Tensor, torch.Tensor]]


def rotary(queries: torch.Tensor, keys: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate adjacent channel pairs at absolute positions in [batch, time, head, channel]."""
    width = queries.shape[-1]
    channels = torch.arange(0, width, 2, device=queries.device, dtype=torch.float32)
    angles = positions.float()[:, None] * (ROPE_BASE ** (-channels / width))
    cosine = angles.cos()[None, :, None, :]
    sine = angles.sin()[None, :, None, :]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        """Apply the same rotation to every head without rotating values."""
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), dim=-1).flatten(-2)

    return rotate(queries), rotate(keys)


@dataclass(slots=True)
class _GraphDecodeStep:
    position: torch.Tensor
    # All attention applications of a given capacity share these per-step tensors.
    attention: dict[int, tuple[torch.Tensor, torch.Tensor]]


class _GraphAttentionCache:
    def __init__(self) -> None:
        self.positions: dict[int, torch.Tensor] = {}
        # A preview can reuse packed weights without modifying the live training model.
        self.projections: dict[nn.Module, torch.Tensor] = {}
        self.mask_values: tuple[torch.Tensor, torch.Tensor] | None = None

    def prepare(self, capacity: int, keys: torch.Tensor) -> None:
        if capacity not in self.positions:
            self.positions[capacity] = torch.arange(capacity, device=keys.device)
        if self.mask_values is None:
            self.mask_values = (keys.new_zeros(()), keys.new_full((), -torch.inf))

    def step(self, position: torch.Tensor) -> _GraphDecodeStep:
        attention = {}
        if self.mask_values is not None:
            visible, masked = self.mask_values
            for capacity, positions in self.positions.items():
                # Before wrap the populated slots are [0, position]; after wrap all
                # slots hold legal recent tokens. The additive mask is [1, capacity],
                # contiguous with an aligned row stride for the FP16 release capacities.
                mask = torch.where(positions <= position, visible, masked).unsqueeze(0)
                attention[capacity] = (position.remainder(capacity), mask)
        return _GraphDecodeStep(position, attention)


@dataclass(slots=True)
class _MixerState:
    """Hold the cached inputs for one application of a token mixer."""

    graph: _GraphAttentionCache
    kv: tuple[torch.Tensor, torch.Tensor] | None = None
    history: torch.Tensor | None = None

    def prefill_attention(
        self, keys: torch.Tensor, values: torch.Tensor, capacity: int
    ) -> None:
        """Copy the legal prompt tail into slots indexed by absolute position."""
        shape = (keys.shape[0], capacity, *keys.shape[2:])
        buffers = (keys.new_empty(shape), values.new_empty(shape))
        length = keys.shape[1]
        start = max(0, length - capacity)
        slot = start % capacity
        split = min(length - start, capacity - slot)
        for buffer, projected in zip(buffers, (keys, values)):
            buffer[:, slot:slot + split].copy_(projected[:, start:start + split])
            if start + split < length:
                buffer[:, :length - start - split].copy_(projected[:, start + split:])
        self.graph.prepare(capacity, keys)
        if length < capacity:
            # Fixed-shape attention reads even masked slots.
            for buffer in buffers:
                buffer[:, length:].zero_()
        self.kv = buffers

    def append_attention(
        self, keys: torch.Tensor, values: torch.Tensor, step: _GraphDecodeStep
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.kv is not None
        key_buffer, value_buffer = self.kv
        slot, mask = step.attention[key_buffer.shape[1]]
        key_buffer.index_copy_(1, slot, keys)
        value_buffer.index_copy_(1, slot, values)
        return key_buffer, value_buffer, mask

    def prefill_convolution(self, padded: torch.Tensor, length: int) -> None:
        # Own the small history instead of retaining the prompt buffer.
        self.history = padded[..., length:].clone()

    def append_convolution(self, gated_values: torch.Tensor) -> torch.Tensor:
        assert self.history is not None
        padded = torch.cat((self.history, gated_values), dim=-1)
        self.history.copy_(padded[..., 1:])
        return padded


class DecodeCache:
    """Keep graph decode state for one prefilled inference sequence."""

    def __init__(self) -> None:
        self._mixers: list[_MixerState] = []
        self._graph: _GraphAttentionCache | None = None

    def _prefill_states(self) -> Iterator[_MixerState]:
        self._mixers.clear()
        self._graph = _GraphAttentionCache()
        return self._new_mixer_states(self._graph)

    def _new_mixer_states(self, graph: _GraphAttentionCache) -> Iterator[_MixerState]:
        """Allocate state per mixer application, including every loop pass."""
        while True:
            state = _MixerState(graph)
            self._mixers.append(state)
            yield state


class InputEmbeddings(nn.Module):
    """Look up token vectors. Attention applies position information to queries and keys."""

    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        self.context_length = config.context_length
        width = config.token_embedding_dim or config.embedding_dim
        self.token_embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.projection = (nn.Linear(width, config.embedding_dim, bias=False)
                           if config.token_embedding_dim is not None else None)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed a prompt or a single incremental token."""
        if token_ids.ndim != 2 or not 0 < token_ids.shape[1] <= self.context_length:
            raise ValueError("Expected [batch, time] token IDs within the context length.")
        vectors = self.token_embedding(token_ids)
        if self.projection is None:
            return vectors
        # Keep the residual stream in FP32 under training autocast.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            return self.projection(vectors)


def _projection_input(vectors: torch.Tensor) -> torch.Tensor:
    """Share a single autocast activation across projections instead of saving one per linear."""
    if torch.is_autocast_enabled("cuda"):
        return vectors.to(torch.get_autocast_dtype("cuda"))
    return vectors


class CausalAttentionHead(nn.Module):
    """Store one head's weights separately for checkpoint and optimizer identity."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.embedding_dim
        head_dim = dim // config.num_heads
        self.query = nn.Linear(dim, head_dim, bias=False)
        self.key = nn.Linear(dim, head_dim, bias=False)
        self.value = nn.Linear(dim, head_dim, bias=False)


class MultiHeadAttention(nn.Module):
    """Mix causal attention heads, with optional local windows and token-wise gates."""

    def __init__(self, config: ModelConfig, window: int | None = None, *, passes: int = 1):
        super().__init__()
        self.window = window
        self.context_length = config.context_length
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        if self.head_dim % 2:
            raise ValueError("RoPE needs an even number of channels per head.")
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.cross_loop_gate = nn.Parameter(torch.zeros(self.num_heads)) if passes > 1 and window is None else None
        self.heads = nn.ModuleList(CausalAttentionHead(config) for _ in range(config.num_heads))
        self.register_parameter("qkv_weight", None)
        self.head_gate = (
            nn.Linear(config.embedding_dim, config.num_heads, bias=False)
            if config.attention_head_gating else None
        )
        self.output = nn.Linear(config.embedding_dim, config.embedding_dim)

    @staticmethod
    def _attend(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                mask: torch.Tensor | None) -> torch.Tensor:
        """Use triangular causality for full sequences, or the populated slots for one query."""
        return F.scaled_dot_product_attention(
            queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
            attn_mask=mask, is_causal=mask is None,
        ).transpose(1, 2)

    def _packed_weight(self) -> torch.Tensor:
        """Stack weights, not activations, so one projection serves all heads."""
        return torch.cat([getattr(head, part).weight
                          for part in ("query", "key", "value") for head in self.heads])

    @torch.no_grad()
    def _fuse_qkv(self) -> None:
        """Pack once when weights will no longer be updated."""
        if self.heads is not None:
            self.qkv_weight = nn.Parameter(self._packed_weight(), requires_grad=False)
            self.heads = None

    def forward(
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, step: _GraphDecodeStep | None = None,
        memory: _LoopMemory | None = None,
    ) -> torch.Tensor:
        """Keep first-pass global keys and values available to subsequent passes."""
        inputs = _projection_input(vectors)
        weight = self.qkv_weight
        if state is not None:
            # Pack and cast once per distinct attention layer, not per pass or token.
            if self not in state.graph.projections:
                packed = weight if weight is not None else self._packed_weight()
                state.graph.projections[self] = packed.to(inputs.dtype)
            weight = state.graph.projections[self]
        elif weight is None:
            weight = self._packed_weight()
        qkv = F.linear(inputs, weight)
        queries, keys, values = qkv.unflatten(-1, (3, self.num_heads, self.head_dim)).unbind(dim=2)
        # Normalize per head before rotation. The ring-buffer slot is not the token position.
        positions = step.position if step is not None else torch.arange(vectors.shape[1], device=vectors.device)
        queries, keys = rotary(self.q_norm(queries.float()), self.k_norm(keys.float()), positions)
        queries, keys = queries.to(values.dtype), keys.to(values.dtype)

        previous = memory.get(self) if memory is not None else None
        window = CROSS_LOOP_WINDOW if previous is not None else self.window
        mask = None
        if step is not None:
            assert state is not None
            keys, values, mask = state.append_attention(keys, values, step)
        elif state is not None:
            state.prefill_attention(keys, values, min(window or self.context_length, self.context_length))

        # Keep the gradient path through pass one. During decoding these are references
        # to the already updated full-length cache, not a second copy of its contents.
        if self.cross_loop_gate is not None and memory is not None and previous is None:
            memory[self] = (keys, values)
        if step is None and window is not None:
            outputs = flash_attn_func(queries, keys, values, causal=True, window_size=(window - 1, 0))
        else:
            outputs = self._attend(queries, keys, values, mask)
        if previous is not None:
            global_mask = step.attention[self.context_length][1] if step is not None else None
            global_output = self._attend(queries, *previous, global_mask)
            weight = self.cross_loop_gate.sigmoid().to(outputs.dtype).view(1, 1, -1, 1)
            outputs = torch.lerp(outputs, global_output, weight)
        if self.head_gate is not None:
            outputs = outputs * torch.sigmoid(self.head_gate(inputs)).unsqueeze(-1)
        combined = outputs.flatten(2)
        # Match the residual stream dtype, FP32 under training autocast.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            return self.output(combined.to(vectors.dtype))


class GatedShortConvolution(nn.Module):
    """Mix recent tokens with a depthwise convolution and two learned gates."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.embedding_dim
        self.kernel_size = config.conv_kernel_size
        self.input_projection = nn.Linear(dim, 3 * dim)
        self.convolution = nn.Conv1d(dim, dim, self.kernel_size, groups=dim)
        self.output_projection = nn.Linear(dim, dim)

    def forward(
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, step: _GraphDecodeStep | None = None
    ) -> torch.Tensor:
        input_gate, values, output_gate = self.input_projection(vectors).chunk(3, dim=-1)
        # Keep the gate products in the residual stream dtype.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            gated_values = (input_gate.to(vectors.dtype) * values).transpose(1, 2)
            if step is not None:
                assert state is not None
                padded = state.append_convolution(gated_values)
            else:
                # Only pad on the left: future tokens never enter the convolution.
                padded = F.pad(gated_values, (self.kernel_size - 1, 0))
                if state is not None:
                    state.prefill_convolution(padded, vectors.shape[1])
            mixed = self.convolution(padded).transpose(1, 2)
            return self.output_projection(output_gate * mixed)


class SwiGLUFeedForward(nn.Module):
    """Gate features with a separate SiLU projection at each position."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_projection = nn.Linear(config.embedding_dim, config.feed_forward_dim)
        self.value_projection = nn.Linear(config.embedding_dim, config.feed_forward_dim)
        self.output_projection = nn.Linear(config.feed_forward_dim, config.embedding_dim)
        self.product_limit = config.swiglu_product_limit

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        inputs = _projection_input(vectors)
        gate = F.silu(self.gate_projection(inputs))
        product = gate * self.value_projection(inputs)
        if self.product_limit is not None:
            # Bound what the down-projection sees without rescaling ordinary activations.
            product = product.clamp(-self.product_limit, self.product_limit)
        # Match the residual stream dtype, FP32 under training autocast.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            return self.output_projection(product.to(vectors.dtype))


class TransformerBlock(nn.Module):
    """Apply separately normalized token mixing and feed-forward residual branches."""

    def __init__(self, config: ModelConfig, spec: BlockSpec, passes: int = 1):
        super().__init__()
        # Each application controls its own writes while sharing the expensive projections.
        self.mixer_gates = nn.ModuleList(nn.Linear(config.embedding_dim, 1) for _ in range(passes))
        self.ffn_gates = nn.ModuleList(nn.Linear(config.embedding_dim, 1) for _ in range(passes))
        self.register_parameter("pass_scale", None)
        self.attention_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.post_mixer_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        match spec:
            case "convolution":
                self.mixer = GatedShortConvolution(config)
            case "global":
                self.mixer = MultiHeadAttention(config, passes=passes)
            case ("local", int(window)) if window > 0:
                self.mixer = MultiHeadAttention(config, window=window)
            case _:
                raise ValueError(f"Invalid block specification: {spec!r}")
        self.feed_forward_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.post_feed_forward_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.feed_forward = (
            SwiGLUFeedForward(config) if config.feed_forward_type == "swiglu"
            else nn.Sequential(
                nn.Linear(config.embedding_dim, config.feed_forward_dim),
                nn.ReLU(),
                nn.Linear(config.feed_forward_dim, config.embedding_dim),
            )
        )

    def forward(
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, step: _GraphDecodeStep | None = None,
        pass_index: int = 0, memory: _LoopMemory | None = None,
    ) -> torch.Tensor:
        """Mix tokens, then apply the two residual updates for this pass."""
        normalized = self._normalize(vectors, self.attention_norm, pass_index, 0)
        if isinstance(self.mixer, GatedShortConvolution):
            mixed = self.mixer(normalized, state=state, step=step)
        else:
            mixed = self.mixer(normalized, state=state, step=step, memory=memory)
        return self.finish_block(vectors, normalized, mixed, pass_index, decoding=step is not None)

    def _normalize(self, vectors: torch.Tensor, norm: nn.RMSNorm, pass_index: int, branch: int) -> torch.Tensor:
        """Fold signed progress into the RMSNorm weights, not a per-token tensor."""
        if self.pass_scale is None:
            return norm(vectors)
        progress = 2 * pass_index / (len(self.mixer_gates) - 1) - 1
        weight = norm.weight * (1 + progress * self.pass_scale[branch])
        return F.rms_norm(vectors, norm.normalized_shape, weight, norm.eps)

    def finish_block(self, vectors: torch.Tensor, normalized: torch.Tensor, mixed: torch.Tensor,
                     pass_index: int, *, decoding: bool = False) -> torch.Tensor:
        """Gate after normalization so small writes stay small, including in cached decoding."""
        gate = self.mixer_gates[pass_index](normalized)
        vectors = _residual_update(vectors, mixed, self.post_mixer_norm, gate, decoding)
        normalized = self._normalize(vectors, self.feed_forward_norm, pass_index, 1)
        features = self.feed_forward(normalized)
        gate = self.ffn_gates[pass_index](normalized)
        return _residual_update(vectors, features, self.post_feed_forward_norm, gate, decoding)


def _residual_update(vectors: torch.Tensor, branch: torch.Tensor, norm: nn.RMSNorm,
                     gate: torch.Tensor, decoding: bool) -> torch.Tensor:
    """Use a single kernel only for the fixed one-token inference shape."""
    if decoding:
        from .decode_residual import decode_residual

        return decode_residual(vectors, branch, norm, gate)
    update = norm(branch.to(vectors.dtype))
    return torch.addcmul(vectors, gate.to(vectors.dtype).sigmoid(), update)


class L2NormBlock(nn.Module):
    """Normalize each token's hidden vector without learned parameters."""

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return F.normalize(vectors, dim=-1, eps=1e-6)


def _build_block(config: ModelConfig, spec: BlockSpec, passes: int = 1) -> nn.Module:
    """Build a non-loop block for either the outer stack or a shared core."""
    if spec == "l2-norm":
        return L2NormBlock()
    if spec == "slots":
        return SlotMemory(config.embedding_dim)
    return TransformerBlock(config, spec, passes)


def _apply_block(
    block: nn.Module, vectors: torch.Tensor, states: Iterator[_MixerState] | None,
    step: _GraphDecodeStep | None, pass_index: int = 0, memory: _LoopMemory | None = None,
) -> torch.Tensor:
    """Give each cached mixer application its own history; token-wise blocks need none."""
    if isinstance(block, TransformerBlock):
        state = next(states) if states is not None else None
        return block(vectors, state=state, step=step, pass_index=pass_index, memory=memory)
    if isinstance(block, SlotMemory):
        return block(vectors, state=next(states) if states is not None else None, step=step)
    return block(vectors)


class _SharedCore(nn.ModuleList):
    """Run the shared blocks with the gates and optional cache for one pass."""

    def forward(self, vectors: torch.Tensor, pass_index: int, states: Iterator[_MixerState] | None,
                step: _GraphDecodeStep | None, memory: _LoopMemory) -> torch.Tensor:
        """Keep each pass visible to the non-finite forward tracer."""
        for block in self:
            vectors = _apply_block(block, vectors, states, step, pass_index, memory)
        return vectors


def _narrower(config: ModelConfig, width: int) -> ModelConfig:
    """Round the FFN to 32-channel groups and shrink heads below the original head width."""
    head_dim = min(width, config.embedding_dim // config.num_heads)
    if width <= 0 or width % head_dim or head_dim % 2:
        raise ValueError("A stage needs whole attention heads with even channel counts.")
    groups = round(width * config.feed_forward_dim / (32 * config.embedding_dim))
    return replace(config, embedding_dim=width, num_heads=width // head_dim,
                   feed_forward_dim=32 * max(1, groups))


class PyramidCore(_SharedCore):
    """Execute the mirrored width changes within a pass, never across tokens or passes."""

    def __init__(self, config: ModelConfig, spec: Pyramid):
        n = len(spec.blocks)
        self.widths = spec.widths
        if (len(self.widths) != n or self.widths[0] != config.embedding_dim
                or self.widths != self.widths[::-1]
                or any(self.widths[i] < self.widths[i + 1] for i in range(n // 2))):
            raise ValueError("Pyramid widths must mirror a descending path from the embedding width.")
        super().__init__(_build_block(_narrower(config, width), block, spec.passes)
                         for width, block in zip(self.widths, spec.blocks, strict=True))

        self.read_after = {}
        self.across_passes = False
        if isinstance(spec, BlockReads):
            self.read_after = {end: index for index, end in enumerate(spec.read_after)}
            self.across_passes = spec.across_passes
            self.queries = nn.Parameter(torch.zeros(len(spec.read_after), min(self.widths)))

    def forward(self, vectors, pass_index, states, step, memory, history=None):
        """Save only channels leaving the active stream; restore them in reverse order."""
        skips = []
        if self.read_after:
            # The leading channels survive every width change, even at the centre.
            common = self.queries.size(1)
            start = vectors[..., :common]
            if history is None:
                history = []
            history.append(start)
        for position, (width, block) in enumerate(zip(self.widths, self, strict=True), 1):
            if width < vectors.size(-1):
                skips.append(vectors[..., width:])
                vectors = vectors[..., :width]
            elif width > vectors.size(-1):
                vectors = torch.cat((vectors, skips.pop()), dim=-1)
            vectors = _apply_block(block, vectors, states, step, pass_index, memory)
            if position in self.read_after:
                current = vectors[..., :common]
                history.append(current - start)
                start = _read_blocks(current, history, self.queries[self.read_after[position]])
                vectors = start if width == common else torch.cat((start, vectors[..., common:]), dim=-1)
        return vectors


def _read_blocks(current: torch.Tensor, history: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
    """Reweight completed updates independently per token, never across sequence positions."""
    values = torch.stack(history, dim=-2)
    keys = F.rms_norm(values, query.shape, eps=1e-5)
    logits = F.linear(keys, query[None]).float()
    # Centre on uniform weights: zero queries preserve the existing residual stream,
    # including the reentry gate when the history spans both passes.
    correction = (logits.softmax(dim=-2) * len(history) - 1).to(values.dtype)
    return current + (correction * values).sum(dim=-2)


class LoopBlock(nn.Module):
    """Refine a fixed input with repeated passes through one learned core."""

    def __init__(self, config: ModelConfig, spec: Loop):
        super().__init__()
        if isinstance(spec, Parallel):
            from .parallel_core import ParallelCore

            self.core = ParallelCore(config, spec)
        elif isinstance(spec, Pyramid):
            self.core = PyramidCore(config, spec)
        else:
            self.core = _SharedCore(_build_block(config, block, spec.passes) for block in spec.blocks)
        self.passes = spec.passes
        if self.passes > 1:
            self.reentry_norm = nn.LayerNorm(config.embedding_dim)
            self.message_gate = nn.Linear(2 * config.embedding_dim, 1)
            # Start near the original input, with a nonzero gradient through the first pass.
            nn.init.zeros_(self.message_gate.weight)
            nn.init.constant_(self.message_gate.bias, -2.0)

    def reenter(self, original: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        """Learn how much of the prior pass to keep at each token."""
        inputs = torch.cat((original, previous), dim=-1)
        weight = self.message_gate(inputs).to(original.dtype).sigmoid()
        return self.reentry_norm(torch.lerp(original, previous, weight))

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        """Reinject the original [batch, time, width] state after the first pass."""
        return self._run_passes(vectors)

    def _run_passes(
        self, vectors: torch.Tensor, states: Iterator[_MixerState] | None = None, step: _GraphDecodeStep | None = None
    ) -> torch.Tensor:
        state = vectors
        memory: _LoopMemory = {}
        carry = isinstance(self.core, PyramidCore) and self.core.across_passes
        history = [] if carry else None
        for pass_index in range(self.passes):
            if pass_index:
                state = self.reenter(vectors, state)
            if carry:
                state = self.core(state, pass_index, states, step, memory, history)
            else:
                state = self.core(state, pass_index, states, step, memory)
        return state


class _HourglassBlock(LoopBlock):
    """Process the leading channels at reduced width, bypassing the others unchanged."""

    def __init__(self, config: ModelConfig, spec: Hourglass):
        if not 0 < spec.core_dim < spec.bridge_dim < config.embedding_dim:
            raise ValueError("Hourglass widths must decrease toward the core.")
        super().__init__(_narrower(config, spec.core_dim), spec)
        self.bridge_dim = spec.bridge_dim
        self.core_dim = spec.core_dim
        bridge = _narrower(config, spec.bridge_dim)
        self.down = TransformerBlock(bridge, "convolution")
        self.up = TransformerBlock(bridge, "convolution")

    def _run_passes(self, vectors, states=None, step=None):
        """Keep both skips local to this invocation and aligned at the same token."""
        bridge = _apply_block(self.down, vectors[..., :self.bridge_dim], states, step)
        core = super()._run_passes(bridge[..., :self.core_dim], states, step)
        expanded = torch.cat((core, bridge[..., self.core_dim:]), dim=-1)
        output = _apply_block(self.up, expanded, states, step)
        return torch.cat((output, vectors[..., self.bridge_dim:]), dim=-1)


def _build_layer(config: ModelConfig, spec: BlockSpec | Loop) -> nn.Module:
    """Choose the outer layer while keeping the repeated stack flat."""
    if isinstance(spec, Hourglass):
        return _HourglassBlock(config, spec)
    if isinstance(spec, Loop):
        return LoopBlock(config, spec)
    return _build_block(config, spec)


class _TiedPrediction(nn.Module):
    """Map hidden states to token space and reuse the input table for scoring."""

    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        width = config.token_embedding_dim
        self.projection = nn.Linear(config.embedding_dim, width, bias=False) if width is not None else None

    def forward(self, vectors: torch.Tensor, token_weight: torch.Tensor) -> torch.Tensor:
        if self.projection is not None:
            vectors = self.projection(vectors)
        return F.linear(vectors, token_weight, self.bias)


class LanguageModel(nn.Module):
    """Predict next-token logits from a batch of causal token sequences."""

    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        if not config.num_heads or config.embedding_dim % config.num_heads != 0:
            raise ValueError("Embedding width must be divisible by the head count.")
        self.embeddings = InputEmbeddings(vocab_size, config)
        self.blocks = nn.ModuleList(_build_layer(config, spec) for spec in config.block_schedule)
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.prediction = _TiedPrediction(vocab_size, config)

    def logits(self, vectors: torch.Tensor) -> torch.Tensor:
        """Project final hidden states with the current token embedding matrix."""
        return self.prediction(self.final_norm(vectors), self.embeddings.token_embedding.weight)

    def fuse_qkv_for_inference(self) -> None:
        """Pack each distinct attention module once, after loading checkpoint weights."""
        for module in self.modules():
            if isinstance(module, MultiHeadAttention):
                module._fuse_qkv()

    def hidden(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return causal [batch, time, width] states before the tied prediction head."""
        vectors = self.embeddings(token_ids)
        for block in self.blocks:
            vectors = block(vectors)
        return vectors

    def scores(self, token_ids: torch.Tensor, vectors: torch.Tensor, selection=...) -> torch.Tensor:
        """Score selected positions, keeping the full input available to contextual heads."""
        return self.logits(vectors[selection])

    def forward(self, token_ids: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        """Return [batch, time, vocab] logits, or [batch, vocab] for the last position."""
        return self.scores(token_ids, self.hidden(token_ids), (slice(None), -1) if last_token_only else ...)

    @torch.inference_mode()
    def prefill(self, token_ids: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Fill a fresh graph cache from a prompt and return its last-token logits.

        Capture the graph after prefill; prefilling again replaces its buffers.
        """
        return self._cached_logits(token_ids, cache._prefill_states(), None)

    @torch.inference_mode()
    def forward_graph_token(
        self, token_ids: torch.Tensor, cache: DecodeCache, position: torch.Tensor
    ) -> torch.Tensor:
        """Append one [1, 1] CUDA token after graph-cache prefill.

        The caller owns and advances the [1] CUDA long position within context.
        This updates mixer buffers, not the caller's position counter.
        """
        assert cache._graph is not None
        return self._cached_logits(token_ids, iter(cache._mixers), cache._graph.step(position))

    def _cached_logits(self, token_ids, states, step):
        """Project the newest cached state, omitting scores for earlier prompt tokens."""
        vectors = self._cached_hidden(self.embeddings(token_ids), states, step)
        return self.logits(vectors[:, -1])

    def _cached_hidden(
        self, vectors: torch.Tensor, states: Iterator[_MixerState], step: _GraphDecodeStep | None
    ) -> torch.Tensor:
        for block in self.blocks:
            if isinstance(block, LoopBlock):
                vectors = block._run_passes(vectors, states, step)
            else:
                vectors = _apply_block(block, vectors, states, step)
        return vectors
