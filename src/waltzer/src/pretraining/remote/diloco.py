"""Synchronous DiLoCo outer updates over a worker-supplied CPU transport."""

from collections.abc import Callable
from hashlib import sha256

import torch


class DiLoCo:
    """Keep shared FP32 weights and momentum separate from each rank's live AdamW model."""

    def __init__(self, interval: int, exchange: Callable[[int, torch.Tensor], torch.Tensor],
                 start: Callable[[int, str, int], None]) -> None:
        if type(interval) is not int or interval < 1:
            raise ValueError("DiLoCo requires a positive integer update interval.")
        self.interval = interval
        self._exchange = exchange
        self._start = start

    @torch.no_grad()
    def initialize(self, model: torch.nn.Module, step: int, momentum: torch.Tensor | None) -> None:
        """Check shared state across ranks before allowing the first AdamW update."""
        self._parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self._reference = torch.nn.utils.parameters_to_vector(self._parameters)
        if self._reference.dtype != torch.float32:
            raise ValueError("DiLoCo requires FP32 trainable parameters.")
        self.momentum = (torch.zeros_like(self._reference) if momentum is None
                         else momentum.to(self._reference.device))
        digest = sha256()
        for tensor in (self._reference, self.momentum):
            if not torch.isfinite(tensor).all():
                raise FloatingPointError("Non-finite initial DiLoCo state.")
            digest.update(tensor.cpu().numpy())
        self._start(step, digest.hexdigest(), self._reference.numel())

    @torch.no_grad()
    def merge(self, step: int) -> None:
        """Average reference-minus-local pseudo-gradients, then take one Nesterov step."""
        local = torch.nn.utils.parameters_to_vector(self._parameters)
        torch.sub(self._reference, local, out=local)
        delta = local.half().cpu()
        if not torch.isfinite(delta).all():
            raise FloatingPointError(f"Non-finite DiLoCo delta at step {step}.")
        mean = self._exchange(step, delta)
        if (not isinstance(mean, torch.Tensor) or mean.device.type != "cpu" or mean.dtype != torch.float16
                or mean.shape != local.shape or not mean.is_contiguous()):
            raise ValueError("Expected a contiguous CPU FP16 DiLoCo mean matching the flat parameter vector.")
        if not torch.isfinite(mean).all():
            raise FloatingPointError(f"Non-finite DiLoCo mean at step {step}.")
        direction = local.copy_(mean)
        self.momentum.mul_(0.9).add_(direction)
        direction.add_(self.momentum, alpha=0.9)
        self._reference.add_(direction, alpha=-0.7)
        if not torch.isfinite(self._reference).all():
            raise FloatingPointError(f"Non-finite DiLoCo weights at step {step}.")

        # vector_to_parameters would rebind storage captured by the training graph.
        offset = 0
        for parameter in self._parameters:
            end = offset + parameter.numel()
            parameter.copy_(self._reference[offset:end].view_as(parameter))
            offset = end
