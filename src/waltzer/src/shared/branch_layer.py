"""Independent transformer branches batched over one leading dimension."""

import torch
from flash_attn import flash_attn_func
from torch import nn
from torch.nn import functional as F

from .model import (
    CROSS_LOOP_WINDOW, MultiHeadAttention, _GraphDecodeStep, _LoopMemory, _MixerState,
    _projection_input, rotary,
)


_HEAD_DIM = 64


def _norm(x: torch.Tensor) -> torch.Tensor:
    """Normalize each branch or head separately on the last dimension."""
    return F.rms_norm(x, (x.shape[-1],), eps=1e-5)


def _update(x: torch.Tensor, inputs: torch.Tensor, features: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Gate each branch's normalized write independently at each token."""
    strength = torch.bmm(inputs, gate).to(x.dtype).sigmoid()
    return torch.addcmul(x, strength, _norm(features.to(x.dtype)))


class BranchLayer(nn.Module):
    """Share projections across passes, but never across branches."""

    def __init__(self, branches: int, width: int, window: int | None, context_length: int, passes: int):
        super().__init__()
        if width < _HEAD_DIM or width % _HEAD_DIM:
            raise ValueError("Branch width must be a positive multiple of 64.")
        self.heads = width // _HEAD_DIM
        self.window = window
        self.context_length = context_length

        def weight(inputs: int, outputs: int, *leading: int) -> nn.Parameter:
            """Use the fan-in of one branch, as in a bias-free linear layer."""
            bound = inputs ** -0.5
            return nn.Parameter(torch.empty(*leading, branches, inputs, outputs).uniform_(-bound, bound))

        self.qkv = weight(width, 3 * width)
        self.output = weight(width, width)
        self.gate_up = weight(width, 4 * width)
        self.down = weight(2 * width, width)
        self.mixer_gates = weight(width, 1, passes)
        self.ffn_gates = weight(width, 1, passes)
        self.cross_loop_gate = (
            nn.Parameter(torch.zeros(branches, 1, 1, self.heads, 1)) if passes > 1 and window is None else None
        )

    def _attention(
        self, inputs: torch.Tensor, time: int, state: _MixerState | None,
        step: _GraphDecodeStep | None, memory: _LoopMemory | None,
    ) -> torch.Tensor:
        """Fold branches into the batch only for attention and its KV cache."""
        branches, tokens, width = inputs.shape
        qkv = torch.bmm(inputs, self.qkv).view(-1, time, 3, self.heads, _HEAD_DIM)
        queries, keys, values = qkv.unbind(2)
        positions = step.position if step is not None else torch.arange(time, device=inputs.device)
        queries, keys = rotary(_norm(queries.float()), _norm(keys.float()), positions)
        queries, keys = queries.to(values.dtype), keys.to(values.dtype)

        previous = memory.get(self) if memory is not None else None
        window = CROSS_LOOP_WINDOW if previous is not None else self.window
        mask = None
        if step is not None:
            assert state is not None
            keys, values, mask = state.append_attention(keys, values, step)
        elif state is not None:
            state.prefill_attention(keys, values, min(window or self.context_length, self.context_length))

        if self.cross_loop_gate is not None and memory is not None and previous is None:
            memory[self] = keys, values
        if step is None and window is not None:
            output = flash_attn_func(queries, keys, values, causal=True, window_size=(window - 1, 0))
        else:
            output = MultiHeadAttention._attend(queries, keys, values, mask)
        if previous is not None:
            global_mask = step.attention[self.context_length][1] if step is not None else None
            first = MultiHeadAttention._attend(queries, *previous, global_mask)
            mix = self.cross_loop_gate.sigmoid().to(output.dtype)
            output = torch.lerp(output.unflatten(0, (branches, -1)), first.unflatten(0, (branches, -1)), mix)
        return torch.bmm(output.reshape(branches, tokens, width), self.output)

    def forward(
        self, x: torch.Tensor, pass_index: int, state: _MixerState | None,
        step: _GraphDecodeStep | None, memory: _LoopMemory | None,
    ) -> torch.Tensor:
        """Project all tokens of each branch together, keeping the residual stream's dtype."""
        shape = x.shape
        x = x.flatten(1, 2)
        inputs = _projection_input(_norm(x))
        mixed = self._attention(inputs, shape[2], state, step, memory)
        x = _update(x, inputs, mixed, self.mixer_gates[pass_index])
        inputs = _projection_input(_norm(x))
        gate, up = torch.bmm(inputs, self.gate_up).chunk(2, dim=-1)
        features = torch.bmm(F.silu(gate) * up, self.down)
        return _update(x, inputs, features, self.ffn_gates[pass_index]).view(shape)
