"""Causal convolution and attention blocks for next-token prediction."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from flash_attn import flash_attn_func

from .config import BlockSpec, Loop, ModelConfig


@dataclass(slots=True)
class _GraphDecodeStep:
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
        return _GraphDecodeStep(attention)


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
    """Add learned token and absolute position vectors."""

    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        self.context_length = config.context_length
        self.token_embedding = nn.Embedding(vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        # Keep the tied logits small without letting positions drown out token inputs.
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)

    def forward(self, token_ids: torch.Tensor, *, position: torch.Tensor | None = None) -> torch.Tensor:
        if position is None:
            if token_ids.ndim != 2 or not 0 < token_ids.shape[1] <= self.context_length:
                raise ValueError("Expected [batch, time] token IDs within the context length.")
            position = torch.arange(0, token_ids.shape[1], device=token_ids.device)
        return self.token_embedding(token_ids) + self.position_embedding(position)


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

    def __init__(self, config: ModelConfig, window: int | None = None):
        super().__init__()
        self.window = window
        self.context_length = config.context_length
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.heads = nn.ModuleList(CausalAttentionHead(config) for _ in range(config.num_heads))
        self.register_parameter("qkv_weight", None)
        self.head_gate = (
            nn.Linear(config.embedding_dim, config.num_heads, bias=False)
            if config.attention_head_gating else None
        )
        self.output = nn.Linear(config.embedding_dim, config.embedding_dim)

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
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, step: _GraphDecodeStep | None = None
    ) -> torch.Tensor:
        """Project once and expose [batch, time, heads, head_dim] views to attention."""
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
        if step is not None:
            assert state is not None
            key_buffer, value_buffer, mask = state.append_attention(keys, values, step)
            outputs = F.scaled_dot_product_attention(
                queries.transpose(1, 2), key_buffer.transpose(1, 2),
                value_buffer.transpose(1, 2), attn_mask=mask,
            ).transpose(1, 2)
        elif self.window is not None:
            # The fork counts tokens to the left, excluding the current token.
            outputs = flash_attn_func(
                queries, keys, values, causal=True, window_size=(self.window - 1, 0)
            )
        else:
            outputs = F.scaled_dot_product_attention(
                queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                is_causal=True,
            ).transpose(1, 2)
        if state is not None and step is None:
            capacity = min(self.window, self.context_length) if self.window is not None else self.context_length
            state.prefill_attention(keys, values, capacity)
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
        self.attention_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.post_mixer_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        match spec:
            case "convolution":
                self.mixer = GatedShortConvolution(config)
            case "global":
                self.mixer = MultiHeadAttention(config)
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
        pass_index: int = 0,
    ) -> torch.Tensor:
        """Mix tokens, then apply the two residual updates for this pass."""
        normalized = self.attention_norm(vectors)
        if state is None:
            mixed = self.mixer(normalized)
        else:
            mixed = self.mixer(normalized, state=state, step=step)
        return self.finish_block(vectors, normalized, mixed, pass_index, decoding=step is not None)

    def finish_block(self, vectors: torch.Tensor, normalized: torch.Tensor, mixed: torch.Tensor,
                     pass_index: int, *, decoding: bool = False) -> torch.Tensor:
        """Gate after normalization so small writes stay small, including in cached decoding."""
        gate = self.mixer_gates[pass_index](normalized)
        vectors = _residual_update(vectors, mixed, self.post_mixer_norm, gate, decoding)
        normalized = self.feed_forward_norm(vectors)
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
    return TransformerBlock(config, spec, passes)


def _apply_block(
    block: nn.Module, vectors: torch.Tensor, states: Iterator[_MixerState] | None,
    step: _GraphDecodeStep | None, pass_index: int = 0,
) -> torch.Tensor:
    """Give each cached mixer application its own history; token-wise blocks need none."""
    if isinstance(block, TransformerBlock):
        state = next(states) if states is not None else None
        return block(vectors, state=state, step=step, pass_index=pass_index)
    return block(vectors)


class _SharedCore(nn.ModuleList):
    """Run the shared blocks with the gates and optional cache for one pass."""

    def forward(self, vectors: torch.Tensor, pass_index: int, states: Iterator[_MixerState] | None,
                step: _GraphDecodeStep | None) -> torch.Tensor:
        """Keep each pass visible to the non-finite forward tracer."""
        for block in self:
            vectors = _apply_block(block, vectors, states, step, pass_index)
        return vectors


class LoopBlock(nn.Module):
    """Refine a fixed input with repeated passes through one learned core."""

    def __init__(self, config: ModelConfig, spec: Loop):
        super().__init__()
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
        for pass_index in range(self.passes):
            if pass_index:
                state = self.reenter(vectors, state)
            state = self.core(state, pass_index, states, step)
        return state


class _TiedPrediction(nn.Module):
    """Own only the bias; the input embedding owns the shared weight."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, vectors: torch.Tensor, token_weight: torch.Tensor) -> torch.Tensor:
        return F.linear(vectors, token_weight, self.bias)


class LanguageModel(nn.Module):
    """Predict next-token logits from a batch of causal token sequences."""

    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        if not config.num_heads or config.embedding_dim % config.num_heads != 0:
            raise ValueError("Embedding width must be divisible by the head count.")
        self.embeddings = InputEmbeddings(vocab_size, config)
        self.blocks = nn.ModuleList(
            LoopBlock(config, spec) if isinstance(spec, Loop) else _build_block(config, spec)
            for spec in config.block_schedule
        )
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.prediction = _TiedPrediction(vocab_size)

    def logits(self, vectors: torch.Tensor) -> torch.Tensor:
        """Project final hidden states with the current token embedding matrix."""
        return self.prediction(self.final_norm(vectors), self.embeddings.token_embedding.weight)

    def fuse_qkv_for_inference(self) -> None:
        """Pack each distinct attention module once, after loading checkpoint weights."""
        for module in self.modules():
            if isinstance(module, MultiHeadAttention):
                module._fuse_qkv()

    def forward(self, token_ids: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        """Return [batch, time, vocab] logits, or [batch, vocab] for the last position."""
        vectors = self.embeddings(token_ids)
        for block in self.blocks:
            vectors = block(vectors)
        if last_token_only:
            vectors = vectors[:, -1, :]
        return self.logits(vectors)

    @torch.inference_mode()
    def prefill(self, token_ids: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Fill a fresh graph cache from a prompt and return its last-token logits.

        Capture the graph after prefill; prefilling again replaces its buffers.
        """
        vectors = self.embeddings(token_ids)
        return self._forward_cached_blocks(vectors, cache._prefill_states(), None)

    @torch.inference_mode()
    def forward_graph_token(
        self, token_ids: torch.Tensor, cache: DecodeCache, position: torch.Tensor
    ) -> torch.Tensor:
        """Append one [1, 1] CUDA token after graph-cache prefill.

        The caller owns and advances the [1] CUDA long position within context.
        This updates mixer buffers, not the caller's position counter.
        """
        assert cache._graph is not None
        vectors = self.embeddings(token_ids, position=position)
        return self._forward_cached_blocks(vectors, iter(cache._mixers), cache._graph.step(position))

    def _forward_cached_blocks(
        self, vectors: torch.Tensor, states: Iterator[_MixerState], step: _GraphDecodeStep | None
    ) -> torch.Tensor:
        for block in self.blocks:
            if isinstance(block, LoopBlock):
                vectors = block._run_passes(vectors, states, step)
            else:
                vectors = _apply_block(block, vectors, states, step)
        return self.logits(vectors[:, -1, :])
