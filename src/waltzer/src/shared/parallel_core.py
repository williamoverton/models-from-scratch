"""Run narrow independent transformer paths between two dense projections."""

import torch
from torch import nn
from torch.nn import functional as F

from .branch_layer import BranchLayer
from .config import ModelConfig, Parallel


class ParallelCore(nn.Module):
    """Use [branch, batch, time, channel] except at explicit exchange points."""

    def __init__(self, config: ModelConfig, spec: Parallel):
        super().__init__()
        self.branches = spec.branches
        self.width = spec.branch_width
        full = self.branches * self.width
        self.split = nn.Linear(config.embedding_dim, full, bias=False)
        self.layers = nn.ModuleList(
            BranchLayer(self.branches, self.width, None if block == 'global' else block[1],
                        config.context_length, spec.passes)
            for block in spec.blocks
        )
        self.expand = nn.Linear(full, config.embedding_dim, bias=False)
        # Matched initial conditions: neither intervention changes the untrained trunk.
        self.exchanges = nn.ParameterDict({str(end): nn.Parameter(torch.zeros(full, full))
                                           for end in spec.mix_after})
        self.queries = nn.Parameter(torch.zeros(self.branches, self.width)) if spec.read_branches else None

    def _split(self, vectors: torch.Tensor) -> torch.Tensor:
        """Place the branch axis first for independent batched matrix products."""
        return vectors.unflatten(-1, (self.branches, self.width)).movedim(2, 0).contiguous()

    def _read(self, history: list[torch.Tensor]) -> torch.Tensor:
        """Let each output branch select from all branches and recorded depths at this token."""
        values = torch.cat(history, dim=0).movedim(0, 2)
        keys = F.rms_norm(values, (self.width,), eps=1e-5)
        scores = F.linear(keys, self.queries).transpose(-1, -2).float()
        weights = scores.softmax(-1) - 1 / values.size(2)
        return (weights @ values).movedim(2, 0).to(values.dtype)

    def forward(self, vectors, pass_index, states, step, memory):
        """Mix only between groups, and let every expansion channel see all final branches."""
        x = self._split(self.split(vectors).to(vectors.dtype))
        history = []
        for depth, layer in enumerate(self.layers, 1):
            x = layer(x, pass_index, next(states) if states is not None else None, step, memory)
            if self.queries is not None and depth % 4 == 0:
                history.append(x)
            if str(depth) in self.exchanges:
                joined = x.movedim(0, 2).flatten(2)
                normalized = F.rms_norm(joined, (joined.size(-1),), eps=1e-5)
                x = x + self._split(F.linear(normalized, self.exchanges[str(depth)])).to(x.dtype)
        if self.queries is not None:
            x = x + self._read(history)
        joined = x.movedim(0, 2).flatten(2)
        return vectors + self.expand(F.rms_norm(joined, (joined.size(-1),), eps=1e-5)).to(vectors.dtype)
