"""Observe shared-core passes on fixed validation windows only."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch.nn import functional as F

from shared.model import LanguageModel, LoopBlock, TransformerBlock
from shared.parallel_core import ParallelCore


def _observe_loop(stack: ExitStack, loop: LoopBlock, prefix: str, metrics: dict[str, torch.Tensor]) -> None:
    """Number passes and core positions from one, including standalone normalization positions."""
    outputs = []

    def observe_output(module, inputs, output):
        current = output.float()
        number = len(outputs) + 1
        metrics[f"{prefix} pass {number} hidden rms"] = current.square().mean().sqrt()
        for earlier, previous in enumerate(outputs, 1):
            metrics[f"{prefix} cosine {earlier}-{number}"] = F.cosine_similarity(previous, current, dim=-1).mean()
        if number == loop.passes:
            outputs.clear()
        else:
            outputs.append(current)

    def observe_gate(name, module, inputs, logits):
        metrics[name] = logits.float().sigmoid().mean()

    def observe_reentry(module, inputs, logits):
        observe_gate(f"{prefix} pass {len(outputs) + 1} reentry gate", module, inputs, logits)

    stack.enter_context(loop.core.register_forward_hook(observe_output))
    if loop.passes > 1:
        stack.enter_context(loop.message_gate.register_forward_hook(observe_reentry))
    if isinstance(loop.core, ParallelCore):
        for depth, projection in loop.core.exchanges.items():
            metrics[f"{prefix} exchange {depth} norm"] = projection.float().norm()
        if loop.core.queries is not None:
            metrics[f"{prefix} branch query norm"] = loop.core.queries.float().norm()
        return
    for position, block in enumerate(loop.core, 1):
        if not isinstance(block, TransformerBlock):
            continue
        for branch, gates in (("mixer", block.mixer_gates), ("ffn", block.ffn_gates)):
            for number, gate in enumerate(gates, 1):
                name = f"{prefix} pass {number} layer {position} {branch} gate"
                stack.enter_context(gate.register_forward_hook(partial(observe_gate, name)))
        cross_loop_gate = getattr(block.mixer, "cross_loop_gate", None)
        if cross_loop_gate is not None:
            metrics[f"{prefix} layer {position} cross-loop gate"] = cross_loop_gate.float().sigmoid().mean()


@contextmanager
def observe_loops(model: LanguageModel) -> Iterator[dict[str, torch.Tensor]]:
    """Collect device scalars from one ordinary validation forward, removing hooks even on error."""
    metrics = {}
    loops = (block for block in model.blocks if isinstance(block, LoopBlock))
    with ExitStack() as stack:
        for index, loop in enumerate(loops, 1):
            _observe_loop(stack, loop, f"loop {index}", metrics)
        yield metrics
