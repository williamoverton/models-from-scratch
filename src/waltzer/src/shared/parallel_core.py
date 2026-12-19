"""Run narrow independent transformer paths between two dense projections."""

import torch
from torch import nn
from torch.nn import functional as F

from .branch_layer import BranchLayer
from .config import Integrated, ModelConfig, Parallel
from .model import TransformerBlock, _apply_block


class ParallelCore(nn.Module):
    """Use [branch, batch, time, channel] except at explicit exchange points."""

    def __init__(self, config: ModelConfig, spec: Parallel):
        super().__init__()
        self.groups = spec.groups
        self.sizes = tuple(count * width for count, width in self.groups)
        self.depth = len(spec.blocks)
        full = sum(self.sizes)
        self.split = nn.Linear(config.embedding_dim, full, bias=False)
        self.layers = nn.ModuleList(
            BranchLayer(count, width, None if block == 'global' else block[1],
                        config.context_length, spec.passes)
            for block in spec.blocks for count, width in self.groups
        )
        self.expand = nn.Linear(full, config.embedding_dim, bias=False)
        self.integrate = (TransformerBlock(config, spec.expansion, spec.passes)
                          if isinstance(spec, Integrated) else None)
        # Matched initial conditions: neither intervention changes the untrained trunk.
        self.exchanges = nn.ParameterDict({str(end): nn.Parameter(torch.zeros(full, full))
                                           for end in spec.mix_after})
        self.read_width = min(width for _, width in self.groups)
        self.queries = (nn.Parameter(torch.zeros(full // self.read_width, self.read_width))
                        if spec.read_branches else None)

    def _split(self, vectors: torch.Tensor) -> list[torch.Tensor]:
        """Place independent branches of each size first for batched matrix products."""
        return [part.unflatten(-1, shape).movedim(2, 0).contiguous()
                for part, shape in zip(vectors.split(self.sizes, -1), self.groups, strict=True)]

    @staticmethod
    def _join(groups: list[torch.Tensor]) -> torch.Tensor:
        """Restore [batch, time, channel] in the original channel order."""
        parts = [x.movedim(0, 2).flatten(2) for x in groups]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _read(self, history: list[torch.Tensor]) -> torch.Tensor:
        """Read all depths at the narrowest width; a wider branch contributes several tiles."""
        values = torch.cat(history, dim=-1).unflatten(-1, (-1, self.read_width))
        keys = F.rms_norm(values, (self.read_width,), eps=1e-5)
        scores = F.linear(keys, self.queries).transpose(-1, -2).float()
        weights = scores.softmax(-1) - 1 / values.size(2)
        return (weights @ values).flatten(2).to(values.dtype)

    def forward(self, vectors, pass_index, states, step, memory):
        """Mix only between groups, and let every expansion channel see all final branches."""
        groups = self._split(self.split(vectors).to(vectors.dtype))
        layers = iter(self.layers)
        history = []
        for depth in range(1, self.depth + 1):
            groups = [next(layers)(x, pass_index, next(states) if states is not None else None, step, memory)
                      for x in groups]
            read = self.queries is not None and depth % 4 == 0
            exchange = str(depth) in self.exchanges
            if read or exchange or depth == self.depth:
                joined = self._join(groups)
            if read:
                history.append(joined)
            if exchange:
                normalized = F.rms_norm(joined, (joined.size(-1),), eps=1e-5)
                update = F.linear(normalized, self.exchanges[str(depth)])
                groups = self._split(joined + update.to(joined.dtype))
        if self.queries is not None:
            joined = joined + self._read(history)
        result = vectors + self.expand(F.rms_norm(joined, (joined.size(-1),), eps=1e-5)).to(vectors.dtype)
        if self.integrate is not None:
            result = _apply_block(self.integrate, result, states, step, pass_index, memory)
        return result
