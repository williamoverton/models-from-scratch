"""Causal convolution and attention blocks for next-token prediction."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .config import BlockSpec, Loop, ModelConfig
from .copy_head import CopyHead
from .precision import use_bf16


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

    def __init__(self, *, copy_scale: float = 1.0) -> None:
        self.copy_scale = copy_scale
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
        self.token_embedding = nn.Embedding(vocab_size, config.embedding_dim)
        nn.init.normal_(self.token_embedding.weight, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed a prompt or a single incremental token."""
        if token_ids.ndim != 2 or not 0 < token_ids.shape[1] <= self.context_length:
            raise ValueError("Expected [batch, time] token IDs within the context length.")
        return self.token_embedding(token_ids)


def _projection_input(vectors: torch.Tensor) -> torch.Tensor:
    """Share a single autocast activation across projections instead of saving one per linear."""
    if torch.is_autocast_enabled("cuda"):
        return vectors.to(torch.get_autocast_dtype("cuda"))
    return vectors


def _residual_projection(layer: nn.Linear, inputs: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Keep Turing's sensitive projections in FP32; native BF16 has enough exponent range."""
    if inputs.dtype == torch.bfloat16:
        return layer(inputs).to(dtype)
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        return layer(inputs.to(dtype))


def _local_attention(queries, keys, values, window):
    """Pack equal-length rows without allowing attention across their boundaries."""
    bounds = (window - 1, 0)
    if queries.dtype != torch.bfloat16 and not use_bf16():
        from flash_attn import flash_attn_func

        return flash_attn_func(queries, keys, values, causal=True, window_size=bounds)

    from torch.nn.attention.varlen import varlen_attn

    batch, length = queries.shape[:2]
    offsets = torch.arange(0, (batch + 1) * length, length, device=queries.device, dtype=torch.int32)
    output = varlen_attn(
        queries.flatten(0, 1), keys.flatten(0, 1), values.flatten(0, 1),
        offsets, offsets, length, length, window_size=bounds,
    )
    return output.unflatten(0, (batch, length))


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
    """Mix causal attention heads with token-wise gates and optional local windows."""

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
        self.head_gate = nn.Linear(config.embedding_dim, config.num_heads, bias=False)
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
            outputs = _local_attention(queries, keys, values, window)
        else:
            outputs = self._attend(queries, keys, values, mask)
        if previous is not None:
            global_mask = step.attention[self.context_length][1] if step is not None else None
            global_output = self._attend(queries, *previous, global_mask)
            weight = self.cross_loop_gate.sigmoid().to(outputs.dtype).view(1, 1, -1, 1)
            outputs = torch.lerp(outputs, global_output, weight)
        outputs = outputs * torch.sigmoid(self.head_gate(inputs)).unsqueeze(-1)
        return _residual_projection(self.output, outputs.flatten(2), vectors.dtype)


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
        product = product.clamp(-self.product_limit, self.product_limit)
        return _residual_projection(self.output_projection, product, vectors.dtype)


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
                self.mixer = MultiHeadAttention(config, passes=passes)
            case ("local", int(window)) if window > 0:
                self.mixer = MultiHeadAttention(config, window=window)
            case _:
                raise ValueError(f"Invalid block specification: {spec!r}")
        self.feed_forward_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.post_feed_forward_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.feed_forward = SwiGLUFeedForward(config)

    def forward(
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, step: _GraphDecodeStep | None = None,
        pass_index: int = 0, memory: _LoopMemory | None = None,
    ) -> torch.Tensor:
        """Mix tokens, then apply the two residual updates for this pass."""
        normalized = self.attention_norm(vectors)
        if isinstance(self.mixer, GatedShortConvolution):
            mixed = self.mixer(normalized, state=state, step=step)
        else:
            mixed = self.mixer(normalized, state=state, step=step, memory=memory)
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


def _apply_block(
    block: TransformerBlock, vectors: torch.Tensor, states: Iterator[_MixerState] | None,
    step: _GraphDecodeStep | None, pass_index: int = 0, memory: _LoopMemory | None = None,
) -> torch.Tensor:
    """Give each cached mixer application its own history."""
    state = next(states) if states is not None else None
    return block(vectors, state=state, step=step, pass_index=pass_index, memory=memory)


class ResidualReadCore(nn.ModuleList):
    """Read completed groups with the same learned queries and fresh history each pass."""

    def __init__(self, config: ModelConfig, spec: Loop):
        super().__init__(TransformerBlock(config, block, spec.passes) for block in spec.blocks)
        self.read_after = {end: index for index, end in enumerate(spec.read_after)}
        self.queries = nn.Parameter(torch.zeros(len(spec.read_after), config.embedding_dim))

    def forward(self, vectors, pass_index, states, step, memory):
        """Read this pass's input and the net update from each completed group."""
        start = vectors
        history = [start]
        for position, block in enumerate(self, 1):
            vectors = _apply_block(block, vectors, states, step, pass_index, memory)
            if position in self.read_after:
                history.append(vectors - start)
                vectors = _read_blocks(vectors, history, self.queries[self.read_after[position]])
                start = vectors
        return vectors


def _read_blocks(current: torch.Tensor, history: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
    """Reweight completed updates independently per token, never across sequence positions."""
    values = torch.stack(history, dim=-2)
    keys = F.rms_norm(values, query.shape, eps=1e-5)
    logits = F.linear(keys, query[None]).float()
    # Centre on uniform weights so zero queries preserve the existing residual stream.
    correction = (logits.softmax(dim=-2) * len(history) - 1).to(values.dtype)
    return current + (correction * values).sum(dim=-2)


class LoopBlock(nn.Module):
    """Refine a fixed input with repeated passes through one learned core."""

    def __init__(self, config: ModelConfig, spec: Loop):
        super().__init__()
        self.core = ResidualReadCore(config, spec)
        self.passes = spec.passes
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
        for pass_index in range(self.passes):
            if pass_index:
                state = self.reenter(vectors, state)
            state = self.core(state, pass_index, states, step, memory)
        return state


def _build_layer(config: ModelConfig, spec: BlockSpec | Loop) -> nn.Module:
    if isinstance(spec, Loop):
        return LoopBlock(config, spec)
    return TransformerBlock(config, spec)


class _TiedPrediction(nn.Module):
    """Map hidden states to token space and reuse the input table for scoring."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, vectors: torch.Tensor, token_weight: torch.Tensor) -> torch.Tensor:
        return F.linear(vectors, token_weight, self.bias)


class LanguageModel(nn.Module):
    """Mix tied vocabulary predictions with copies of tokens in the causal prefix."""

    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        if not config.num_heads or config.embedding_dim % config.num_heads != 0:
            raise ValueError("Embedding width must be divisible by the head count.")
        self.embeddings = InputEmbeddings(vocab_size, config)
        self.blocks = nn.ModuleList(_build_layer(config, spec) for spec in config.block_schedule)
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.prediction = _TiedPrediction(vocab_size)
        self.pointer = CopyHead(config.embedding_dim, config.copy_dim)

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
        """Score selected positions without excluding earlier input tokens from the copy head."""
        states = self.final_norm(vectors)
        keys = self.pointer.key(states)
        selected = states[selection]
        logits = self.prediction(selected, self.embeddings.token_embedding.weight)
        if (isinstance(selection, tuple) and len(selection) == 2
                and all(isinstance(index, torch.Tensor) and index.ndim == 1 for index in selection)):
            # A selected query may sit inside the sequence: hide later keys, including padding.
            rows, positions = torch.broadcast_tensors(*selection)
            columns = torch.arange(token_ids.size(1), device=token_ids.device)
            future = columns > positions.remainder(token_ids.size(1))[:, None]
            mask = torch.where(future, -torch.inf, 0.0)
            mass = self.pointer(selected[:, None], keys[rows], mask[:, None])
            return self.pointer.mix(logits, token_ids[rows], mass[:, 0])
        mass = self.pointer(states, keys)
        ids = token_ids[:, None, :].expand_as(mass)
        return self.pointer.mix(logits, ids[selection], mass[selection])

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor, reduction: str = "mean",
             *, sparse_targets: bool = False) -> torch.Tensor:
        """Score shifted targets, optionally skipping the vocabulary projection at ignored positions."""
        states = self.final_norm(self.hidden(inputs))
        weight = self.embeddings.token_embedding.weight
        if sparse_targets:
            # The prefix still supplies keys and gradients, but needs no vocabulary logits.
            indices = (targets != -100).nonzero(as_tuple=True)
            logits = self.prediction(states[indices], weight)
            selected = F.cross_entropy(logits, targets[indices], reduction="none")
            nll = selected.new_zeros(targets.shape)
            nll[indices] = selected
        else:
            # Keep the all-token pretraining path static for CUDA Graph capture.
            logits = self.prediction(states, weight)
            nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
        return self.pointer.loss(inputs, states, nll, targets, reduction)

    def forward(self, token_ids: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        """Return [batch, time, vocab] logits, or [batch, vocab] for the last position."""
        return self.scores(token_ids, self.hidden(token_ids), (slice(None), -1) if last_token_only else ...)

    @torch.inference_mode()
    def prefill(self, token_ids: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Fill a fresh graph cache from a prompt and return its last-token logits.

        Capture the graph after prefill; prefilling again replaces its buffers.
        """
        return self._cached_logits(token_ids, cache._prefill_states(), None, cache.copy_scale)

    @torch.inference_mode()
    def forward_graph_token(
        self, token_ids: torch.Tensor, cache: DecodeCache, position: torch.Tensor
    ) -> torch.Tensor:
        """Append one [1, 1] CUDA token after graph-cache prefill.

        The caller owns and advances the [1] CUDA long position within context.
        This updates mixer buffers, not the caller's position counter.
        """
        assert cache._graph is not None
        return self._cached_logits(token_ids, iter(cache._mixers), cache._graph.step(position), cache.copy_scale)

    def _cached_logits(self, token_ids, states, step, copy_scale):
        """Project the newest cached state, omitting scores for earlier prompt tokens."""
        vectors = self._cached_hidden(self.embeddings(token_ids), states, step)
        if copy_scale == 0:
            # Vocabulary-only decoding needs neither pointer projections nor their cache.
            return self.prediction(self.final_norm(vectors[:, -1]), self.embeddings.token_embedding.weight).float()

        # Keep one pointer key and input ID per position, independent of the loop caches.
        hidden = self.final_norm(vectors)
        keys = self.pointer.key(hidden)
        cache = next(states)
        if step is None:
            padding = self.embeddings.context_length - token_ids.size(1)
            cache.kv = (F.pad(keys, (0, 0, 0, padding)), F.pad(token_ids, (0, padding)))
            mask = None
        else:
            key_buffer, id_buffer = cache.kv
            key_buffer.index_copy_(1, step.position, keys)
            id_buffer.index_copy_(1, step.position, token_ids)
            keys, token_ids = key_buffer, id_buffer
            mask = step.attention[key_buffer.size(1)][1]
        mass = self.pointer(hidden[:, -1:], keys, mask)
        if copy_scale != 1:
            # Scale copy vs vocabulary odds, preserving the relative weights of past positions.
            copied = mass.sum(-1, keepdim=True)
            mass = mass / (copied + (1 - copied).clamp_min(0) / copy_scale)
        logits = self.prediction(hidden[:, -1], self.embeddings.token_embedding.weight)
        return self.pointer.mix(logits, token_ids, mass[:, 0])

    def _cached_hidden(
        self, vectors: torch.Tensor, states: Iterator[_MixerState], step: _GraphDecodeStep | None
    ) -> torch.Tensor:
        for block in self.blocks:
            if isinstance(block, LoopBlock):
                vectors = block._run_passes(vectors, states, step)
            else:
                vectors = _apply_block(block, vectors, states, step)
        return vectors
