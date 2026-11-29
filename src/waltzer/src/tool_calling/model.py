"""Causal convolution and attention blocks for next-token prediction."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from flash_attn import flash_attn_func

from .config import BlockSpec, Config, Loop


@dataclass(slots=True)
class _GraphDecodeStep:
    # All attention applications of a given capacity share these per-step tensors.
    attention: dict[int, tuple[torch.Tensor, torch.Tensor]]


class _GraphAttentionCache:
    def __init__(self) -> None:
        self.positions: dict[int, torch.Tensor] = {}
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

    kv: tuple[torch.Tensor, torch.Tensor] | None = None
    history: torch.Tensor | None = None
    graph: _GraphAttentionCache | None = None


class DecodeCache:
    """Keep absolute position and mixer state for one inference sequence."""

    def __init__(self, *, graph: bool = False) -> None:
        self._position = 0
        self._mixers: list[_MixerState] = []
        self._graph = _GraphAttentionCache() if graph else None

    def _mixer_states(self) -> Iterator[_MixerState]:
        """Visit mixer applications in execution order, including every loop pass."""
        if self._position:
            yield from self._mixers
            return
        self._mixers.clear()
        while True:
            state = _MixerState(graph=self._graph)
            self._mixers.append(state)
            yield state


class InputEmbeddings(nn.Module):
    """Add learned token and absolute position vectors."""

    def __init__(self, vocab_size: int, config: Config):
        super().__init__()
        self.context_length = config.context_length
        self.token_embedding = nn.Embedding(vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)

    def forward(self, token_ids: torch.Tensor, *, position: int | torch.Tensor = 0) -> torch.Tensor:
        if isinstance(position, torch.Tensor):
            positions = position
        else:
            if token_ids.ndim != 2 or not 0 < token_ids.shape[1] <= self.context_length - position:
                raise ValueError("Expected [batch, time] token IDs within the context length.")
            positions = torch.arange(position, position + token_ids.shape[1], device=token_ids.device)
        return self.token_embedding(token_ids) + self.position_embedding(positions)


class CausalAttentionHead(nn.Module):
    """Project the full embedding into independent query, key, and value vectors."""

    def __init__(self, config: Config):
        super().__init__()
        dim = config.embedding_dim
        head_dim = dim // config.num_heads
        self.query = nn.Linear(dim, head_dim, bias=False)
        self.key = nn.Linear(dim, head_dim, bias=False)
        self.value = nn.Linear(dim, head_dim, bias=False)

    def forward(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.query(vectors), self.key(vectors), self.value(vectors)


class MultiHeadAttention(nn.Module):
    """Mix causal attention heads, with optional local windows and token-wise gates."""

    def __init__(self, config: Config, window: int | None = None):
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

    @torch.no_grad()
    def _fuse_qkv(self) -> None:
        """Replace the loaded head weights with one packed inference matrix."""
        if self.heads is None:
            return
        weights = [getattr(head, part).weight for part in ("query", "key", "value") for head in self.heads]
        self.qkv_weight = nn.Parameter(torch.cat(weights), requires_grad=False)
        self.heads = None

    def _prefill_kv(
        self, keys: torch.Tensor, values: torch.Tensor, graph: _GraphAttentionCache | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy the legal prompt tail into slots indexed by absolute position."""
        capacity = min(self.window, self.context_length) if self.window is not None else self.context_length
        shape = (keys.shape[0], capacity, self.num_heads, self.head_dim)
        buffers = (keys.new_empty(shape), values.new_empty(shape))
        length = keys.shape[1]
        start = max(0, length - capacity)
        slot = start % capacity
        split = min(length - start, capacity - slot)
        for buffer, projected in zip(buffers, (keys, values)):
            buffer[:, slot:slot + split].copy_(projected[:, start:start + split])
            if start + split < length:
                buffer[:, :length - start - split].copy_(projected[:, start + split:])
        if graph is not None:
            graph.prepare(capacity, keys)
            if length < capacity:
                # Fixed-shape attention reads even masked slots: don't leave them uninitialized.
                for buffer in buffers:
                    buffer[:, length:].zero_()
        return buffers

    def forward(
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, position: int | _GraphDecodeStep = 0
    ) -> torch.Tensor:
        """Mix tokens using packed inference projections or the original per-head projections."""
        if self.qkv_weight is None:
            # Stack directly in FlashAttention's [batch, time, heads, head_dim] layout.
            projected = [head(vectors) for head in self.heads]
            queries, keys, values = (torch.stack(items, dim=2) for items in zip(*projected))
        else:
            # Split the packed result into views with a contiguous head dimension.
            qkv = F.linear(vectors, self.qkv_weight)
            queries, keys, values = qkv.unflatten(-1, (3, self.num_heads, self.head_dim)).unbind(dim=2)
        if isinstance(position, _GraphDecodeStep):
            assert state is not None and state.kv is not None
            key_buffer, value_buffer = state.kv
            slot, mask = position.attention[key_buffer.shape[1]]
            key_buffer.index_copy_(1, slot, keys)
            value_buffer.index_copy_(1, slot, values)
            outputs = F.scaled_dot_product_attention(
                queries.transpose(1, 2), key_buffer.transpose(1, 2),
                value_buffer.transpose(1, 2), attn_mask=mask,
            ).transpose(1, 2)
        elif state is not None and position:
            assert state.kv is not None
            key_buffer, value_buffer = state.kv
            capacity = key_buffer.shape[1]
            slot = position % capacity
            key_buffer[:, slot:slot + 1].copy_(keys)
            value_buffer[:, slot:slot + 1].copy_(values)
            length = min(position + 1, capacity)
            # The newest query can see every populated slot, in any order.
            outputs = F.scaled_dot_product_attention(
                queries.transpose(1, 2), key_buffer[:, :length].transpose(1, 2),
                value_buffer[:, :length].transpose(1, 2), is_causal=False,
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
        if state is not None and isinstance(position, int) and not position:
            state.kv = self._prefill_kv(keys, values, state.graph)
        if self.head_gate is not None:
            outputs = outputs * torch.sigmoid(self.head_gate(vectors)).unsqueeze(-1)
        combined = outputs.flatten(2)
        # Match the residual stream dtype, FP32 under training autocast.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            return self.output(combined.to(vectors.dtype))


class GatedShortConvolution(nn.Module):
    """Mix recent tokens with a depthwise convolution and two learned gates."""

    def __init__(self, config: Config):
        super().__init__()
        dim = config.embedding_dim
        self.kernel_size = config.conv_kernel_size
        self.input_projection = nn.Linear(dim, 3 * dim)
        self.convolution = nn.Conv1d(dim, dim, self.kernel_size, groups=dim)
        self.output_projection = nn.Linear(dim, dim)

    def forward(
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, position: int | _GraphDecodeStep = 0
    ) -> torch.Tensor:
        input_gate, values, output_gate = self.input_projection(vectors).chunk(3, dim=-1)
        # Keep the gate products in the residual stream dtype.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            gated_values = (input_gate.to(vectors.dtype) * values).transpose(1, 2)
            if state is not None and (isinstance(position, _GraphDecodeStep) or position):
                assert state.history is not None
                padded = torch.cat((state.history, gated_values), dim=-1)
                state.history.copy_(padded[..., 1:])
            else:
                # Only pad on the left: future tokens never enter the convolution.
                padded = F.pad(gated_values, (self.kernel_size - 1, 0))
                if state is not None:
                    # Own the small history instead of retaining the prompt buffer.
                    state.history = padded[..., vectors.shape[1]:].clone()
            mixed = self.convolution(padded).transpose(1, 2)
            return self.output_projection(output_gate * mixed)


class SwiGLUFeedForward(nn.Module):
    """Gate features with a separate SiLU projection at each position."""

    def __init__(self, config: Config):
        super().__init__()
        self.gate_projection = nn.Linear(config.embedding_dim, config.feed_forward_dim)
        self.value_projection = nn.Linear(config.embedding_dim, config.feed_forward_dim)
        self.output_projection = nn.Linear(config.feed_forward_dim, config.embedding_dim)
        self.product_limit = config.swiglu_product_limit

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_projection(vectors))
        product = gate * self.value_projection(vectors)
        if self.product_limit is not None:
            # Bound what the down-projection sees without rescaling ordinary activations.
            product = product.clamp(-self.product_limit, self.product_limit)
        # Match the residual stream dtype, FP32 under training autocast.
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            return self.output_projection(product.to(vectors.dtype))


class TransformerBlock(nn.Module):
    """Apply separately normalized token mixing and feed-forward residual branches."""

    def __init__(self, config: Config, spec: BlockSpec):
        super().__init__()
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
        self, vectors: torch.Tensor, *, state: _MixerState | None = None, position: int | _GraphDecodeStep = 0
    ) -> torch.Tensor:
        # Normalize each branch update in the residual stream dtype before adding it.
        normalized = self.attention_norm(vectors)
        if state is None:
            mixed = self.mixer(normalized)
        else:
            mixed = self.mixer(normalized, state=state, position=position)
        vectors = vectors + self.post_mixer_norm(mixed.to(vectors.dtype))
        features = self.feed_forward(self.feed_forward_norm(vectors))
        return vectors + self.post_feed_forward_norm(features.to(vectors.dtype))


class L2NormBlock(nn.Module):
    """Normalize each token's hidden vector without learned parameters."""

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return F.normalize(vectors, dim=-1, eps=1e-6)


def _build_block(config: Config, spec: BlockSpec) -> nn.Module:
    """Build a non-loop block for either the outer stack or a shared core."""
    if spec == "l2-norm":
        return L2NormBlock()
    return TransformerBlock(config, spec)


def _apply_cached_block(
    block: nn.Module, vectors: torch.Tensor, states: Iterator[_MixerState], position: int | _GraphDecodeStep
) -> torch.Tensor:
    """Give token mixers their own history; token-wise blocks need none."""
    if isinstance(block, TransformerBlock):
        return block(vectors, state=next(states), position=position)
    return block(vectors)


class LoopBlock(nn.Module):
    """Refine a fixed input with repeated passes through one learned core."""

    def __init__(self, config: Config, spec: Loop):
        super().__init__()
        self.core = nn.Sequential(*(_build_block(config, block) for block in spec.blocks))
        self.passes = spec.passes
        self.reentry_norm = nn.LayerNorm(config.embedding_dim) if self.passes > 1 else None

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        """Reinject the original [batch, time, width] state after the first pass."""
        state = self.core(vectors)
        if self.reentry_norm is not None:
            for _ in range(self.passes - 1):
                state = self.core(self.reentry_norm(state + vectors))
        return state

    def _forward_cached(
        self, vectors: torch.Tensor, states: Iterator[_MixerState], position: int | _GraphDecodeStep
    ) -> torch.Tensor:
        """Use separate mixer histories for each pass through the shared core."""
        state = vectors
        for pass_index in range(self.passes):
            if pass_index and self.reentry_norm is not None:
                state = self.reentry_norm(state + vectors)
            for block in self.core:
                state = _apply_cached_block(block, state, states, position)
        return state


class LanguageModel(nn.Module):
    """Predict next-token logits from a batch of causal token sequences."""

    def __init__(self, vocab_size: int, config: Config):
        super().__init__()
        if not config.num_heads or config.embedding_dim % config.num_heads != 0:
            raise ValueError("Embedding width must be divisible by the head count.")
        self.embeddings = InputEmbeddings(vocab_size, config)
        self.blocks = nn.ModuleList(
            LoopBlock(config, spec) if isinstance(spec, Loop) else _build_block(config, spec)
            for spec in config.block_schedule
        )
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.prediction = nn.Linear(config.embedding_dim, vocab_size)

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
        return self.prediction(self.final_norm(vectors))

    @torch.inference_mode()
    def forward_cached(self, token_ids: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Return [batch, vocab] logits for a prompt or a single appended token."""
        position = cache._position
        if position and token_ids.ndim == 2 and token_ids.shape[1] != 1:
            raise ValueError("Expected one new token per sequence after prefill.")
        vectors = self.embeddings(token_ids, position=position)
        logits = self._forward_cached_blocks(vectors, cache._mixer_states(), position)
        cache._position += token_ids.shape[1]
        return logits

    @torch.inference_mode()
    def forward_graph_token(
        self, token_ids: torch.Tensor, cache: DecodeCache, position: torch.Tensor
    ) -> torch.Tensor:
        """Append one [1, 1] CUDA token after graph-cache prefill.

        The caller owns and advances the [1] CUDA long position within context.
        This updates mixer buffers, not the CPU or CUDA position counters.
        """
        assert cache._graph is not None
        vectors = self.embeddings(token_ids, position=position)
        return self._forward_cached_blocks(vectors, iter(cache._mixers), cache._graph.step(position))

    def _forward_cached_blocks(
        self, vectors: torch.Tensor, states: Iterator[_MixerState], position: int | _GraphDecodeStep
    ) -> torch.Tensor:
        for block in self.blocks:
            if isinstance(block, LoopBlock):
                vectors = block._forward_cached(vectors, states, position)
            else:
                vectors = _apply_cached_block(block, vectors, states, position)
        return self.prediction(self.final_norm(vectors[:, -1, :]))
