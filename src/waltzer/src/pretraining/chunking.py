"""Fixed-capacity causal routing and confidence-weighted dechunking (H-Net §2.2)."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _scan(update, retain):
    """Inclusive affine scan: state[t] = update[t] + retain[t] * state[t-1]."""
    length = update.size(1)
    if length <= 1:
        return update

    # Compose adjacent pairs to solve all odd positions at half resolution.
    # Reconstruct the intervening evens from their now-known predecessors.
    odd = _scan(
        torch.addcmul(update[:, 1::2], retain[:, 1::2], update[:, :-1:2]),
        retain[:, 1::2] * retain[:, :-1:2],
    )
    even = torch.addcmul(update[:, 2::2], retain[:, 2::2], odd[:, :(length - 1) // 2])
    if length % 2:
        pairs = torch.stack((odd, even), dim=2).flatten(1, 2)
        return torch.cat((update[:, :1], pairs), dim=1)
    pairs = torch.stack((odd[:, :-1], even), dim=2).flatten(1, 2)
    return torch.cat((update[:, :1], pairs, odd[:, -1:]), dim=1)


@dataclass(frozen=True)
class Route:
    """Packed anchors and the causal map back to their input positions."""

    vectors: torch.Tensor
    valid: torch.Tensor
    indices: torch.Tensor
    ratio_loss: torch.Tensor
    probabilities: torch.Tensor
    boundaries: torch.Tensor
    _slots: torch.Tensor
    _input_valid: torch.Tensor

    def smooth(self, values):
        """Run the packed EMA in FP32. Padding holds the last state for prefill."""
        p = self.probabilities.gather(1, self.indices).masked_fill(~self.valid, 0).unsqueeze(-1)
        # Direct products allow exact resets at p=1 without log(0) or division.
        return _scan(values.float() * p, 1 - p).to(values.dtype)

    def expand(self, values):
        """Smooth once and broadcast from the most recent boundary."""
        return self.broadcast(self.smooth(values))

    def broadcast(self, smoothed):
        """Apply a straight-through confidence gate at every valid input position."""
        latest = smoothed.gather(1, self._slots.unsqueeze(-1).expand(-1, -1, smoothed.size(-1)))
        p = self.probabilities
        confidence = torch.where(self.boundaries, p, 1 - p)
        gate = confidence + (1 - confidence).detach()
        return latest * gate.masked_fill(~self._input_valid, 0).to(latest.dtype).unsqueeze(-1)


class Router(nn.Module):
    """Select contextual anchors without a host-side count or lookahead."""

    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, 64, bias=False)
        self.k = nn.Linear(dim, 64, bias=False)

    def probability(self, query, previous_key):
        """Map adjacent projected states to a boundary probability in [0, 1]."""
        similarity = F.cosine_similarity(query.float(), previous_key.float(), dim=-1)
        return (1 - similarity.clamp(-1, 1)) * 0.5

    def forward(self, vectors, valid):
        """Pack valid prefixes into at most ceil(length / 2) slots per row."""
        batch, length, dim = vectors.shape
        scores = self.probability(self.q(vectors)[:, 1:], self.k(vectors)[:, :-1])
        p = F.pad(scores, (1, 0), value=1).masked_fill(~valid, 0)
        high = p >= 0.5
        # A boundary blocks only the next position. In each high run, accept
        # candidates 1, 3, 5, ... by counting from the last below-threshold score.
        positions = torch.arange(length, device=vectors.device)
        last_low = torch.where(high, -1, positions).cummax(1).values
        boundaries = (positions - last_low).remainder(2).bool()

        # Boundaries cannot be adjacent. Scatter only positions, not whole vectors.
        counts = boundaries.cumsum(1)
        slots = (counts - 1).clamp_min_(0)
        indices = slots.new_zeros((batch, (length + 1) // 2))
        indices.scatter_add_(1, slots, positions * boundaries)
        packed_valid = positions[:indices.size(1)] < counts[:, -1:]
        packed = vectors.gather(1, indices.unsqueeze(-1).expand(-1, -1, dim))
        packed.masked_fill_(~packed_valid.unsqueeze(-1), 0)

        # H-Net eq. 10 with target ratio N=4, weighted by valid input positions.
        count = valid.sum(dtype=torch.float32).clamp_min(1)
        fraction = counts[:, -1].sum(dtype=torch.float32) / count
        mean = p.sum() / count
        loss = (4 / 3) * (3 * fraction * mean + (1 - fraction) * (1 - mean))
        return Route(packed, packed_valid, indices, loss, p, boundaries, slots, valid)
