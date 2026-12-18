"""Content-addressed working memory with independent learned retention times."""

import torch
from torch import nn
from torch.nn import functional as F


_SLOTS = 8
_WIDTH = 64
_CHUNK = 32


class SlotMemory(nn.Module):
    """Write a shared proposal into eight traces, then query the updated traces."""

    def __init__(self, dim: int):
        super().__init__()
        self.input_norm = nn.RMSNorm(dim, eps=1e-5)
        self.projection = nn.Linear(dim, 2 * _WIDTH + _SLOTS, bias=False)
        # At zero input logit, a slot retains exp(-1 / timescale) per token.
        timescales = torch.logspace(2, 8, _SLOTS, base=2)
        self.write_bias = nn.Parameter(torch.expm1(timescales.reciprocal()).log())
        self.initial = nn.Parameter(torch.empty(_SLOTS, _WIDTH))
        nn.init.normal_(self.initial, std=0.02)
        self.read_bias = nn.Parameter(torch.zeros(_SLOTS))
        self.output = nn.Linear(_WIDTH, dim, bias=False)
        self.output_norm = nn.RMSNorm(dim, eps=1e-5)
        self.gate = nn.Linear(dim, 1)
        future = torch.ones(_CHUNK, _CHUNK, dtype=torch.bool).triu_(1)
        self.register_buffer("future", future, persistent=False)

    def _scan(self, values: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Compute all post-write states [batch, time, slot, width] in FP32."""
        batch, length, _ = values.shape
        size = min(length, _CHUNK)
        pad = -length % size
        if pad:
            values = F.pad(values, (0, 0, 0, pad))
            logits = F.pad(logits, (0, 0, 0, pad))
        chunks = (length + pad) // size
        rates = logits.reshape(batch, chunks, size, _SLOTS)
        # A write at j survives through i with weight exp(prefix[i] - prefix[j]).
        # Mask before exp: the unused upper triangle can contain large positives.
        prefix = (-F.softplus(rates)).cumsum(2)
        survival = prefix.unsqueeze(-1) - prefix.transpose(2, 3).unsqueeze(2)
        survival.masked_fill_(self.future[:size, None, :size], -torch.inf)
        weights = survival.exp() * rates.sigmoid().transpose(2, 3).unsqueeze(2)
        local = torch.bmm(
            weights.reshape(batch * chunks, _SLOTS * size, size),
            values.reshape(batch * chunks, size, _WIDTH),
        ).view(batch, chunks, size, _SLOTS, _WIDTH)

        # Only the chunk boundaries are sequential. Carry gradients across them.
        retention = prefix.exp().unsqueeze(-1)
        carry = self.initial.float().expand(batch, -1, -1)
        starts = [carry]
        ends = local[:, :-1, -1].unbind(1)
        keeps = retention[:, :-1, -1].unbind(1)
        for end, keep in zip(ends, keeps):
            carry = torch.addcmul(end, keep, carry)
            starts.append(carry)
        states = torch.addcmul(local, retention, torch.stack(starts, 1).unsqueeze(2))
        return states.flatten(1, 2)[:, :length]

    def forward(self, vectors: torch.Tensor, *, state=None, step=None) -> torch.Tensor:
        normalized = self.input_norm(vectors)
        values, queries, writes = self.projection(normalized).split((_WIDTH, _WIDTH, _SLOTS), dim=-1)
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            logits = writes.float() + self.write_bias.float()
            if step is None:
                slots = self._scan(values.float(), logits)
                if state is not None:
                    state.history = slots[:, -1].clone()
            else:
                assert state is not None and state.history is not None
                updated = torch.lerp(state.history, values.float(), logits.transpose(1, 2).sigmoid())
                state.history.copy_(updated)
                slots = updated.unsqueeze(1)
            scores = torch.einsum("btsw,btw->bts", slots, queries.float()) * (_WIDTH ** -0.5)
            distribution = (scores + self.read_bias.float()).softmax(-1)
            read = torch.einsum("bts,btsw->btw", distribution, slots)
        update = self.output_norm(self.output(read.to(values.dtype)).to(vectors.dtype))
        gate = self.gate(normalized).to(vectors.dtype).sigmoid()
        return torch.addcmul(vectors, gate, update)
