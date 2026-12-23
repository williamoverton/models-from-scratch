"""One pretraining batch across local GPUs. Only rank zero owns the run and its data."""

from collections.abc import Iterator
from contextlib import contextmanager, ExitStack, suppress
from datetime import timedelta
from math import isfinite
from multiprocessing.connection import Connection
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from shared.model import LanguageModel

from .config import PretrainSettings


def check_devices(gpus: int, batch_size: int) -> None:
    """Require equal slices of the configured global batch without falling back to fewer GPUs."""
    if type(gpus) is not int or gpus < 1 or type(batch_size) is not int or batch_size < 1 or batch_size % gpus:
        raise ValueError("The global batch must be a positive multiple of the requested GPU count.")
    if gpus == 1:
        return
    if not dist.is_nccl_available() or torch.cuda.device_count() < gpus:
        raise RuntimeError(f"Synchronized training requires NCCL and {gpus} visible CUDA GPUs.")
    if any(torch.cuda.get_device_capability(rank)[0] < 8 for rank in range(gpus)):
        raise RuntimeError("Synchronized training requires native BF16 on every selected GPU.")


class _Objective(torch.nn.Module):
    """Put the copy-aware loss inside DDP's forward, not on the unwrapped model."""

    def __init__(self, model: LanguageModel):
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Sum over scored positions, including zero for a completely masked slice."""
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return self.model.loss(inputs, targets, reduction="sum")


class _Rank:
    """Replay local compute and let DDP reduce gradients before fused AdamW runs."""

    def __init__(self, model: LanguageModel, rows: torch.Tensor, rank: int):
        self.model = model
        self.rows = rows[rank]
        self.world_size = len(rows)
        self.batch = torch.empty_like(self.rows, device=torch.device("cuda", rank))
        self.ddp = None

    def backward(self, valid_targets: int) -> torch.Tensor:
        """Return the global mean loss with gradients of that same mean on every rank."""
        self.batch.copy_(self.rows)
        if self.ddp is None:
            # Capture compute before installing DDP's hooks. NCCL and its error handling stay eager.
            objective = torch.cuda.make_graphed_callables(_Objective(self.model), tuple(self.batch))
            self.ddp = DistributedDataParallel(
                objective, device_ids=[self.batch.device.index], forward_sync_buffers=False,
                static_graph=True, gradient_as_bucket_view=True, batched_grad_copy=True,
            )
        self.ddp.zero_grad(set_to_none=True)
        # DDP averages gradients across ranks. Citation masking can leave unequal target counts.
        loss = self.ddp(*self.batch) * (self.world_size / valid_targets)
        loss.backward()
        mean = loss.detach()
        dist.all_reduce(mean, op=dist.ReduceOp.AVG)
        return mean


@contextmanager
def _group(rendezvous: str, rank: int, gpus: int) -> Iterator[None]:
    """Give each process exclusive use of its CUDA device and one private NCCL group."""
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=gpus,
                            device_id=device, timeout=timedelta(minutes=2))
    try:
        yield
    finally:
        dist.destroy_process_group()


def _replica(index: int, readers: list[Connection], rendezvous: str, rows: torch.Tensor,
             config: PretrainSettings, vocab_size: int, latest: Path) -> None:
    """Follow rank zero's updates. Never open shards, publish checkpoints or drive the UI."""
    # Let the headless parent finish the current update and save on a terminal interrupt.
    os.setpgrp()
    rank = index + 1
    for other, reader in enumerate(readers):
        if other != index:
            reader.close()
    with readers[index] as commands, _group(rendezvous, rank, len(rows)):
        # The first command follows rank zero's checkpoint validation and any pending validation save.
        command = commands.recv()
        if command is None:
            return
        model = LanguageModel(vocab_size, config.model).to(torch.device("cuda", rank))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.pretrain_peak_lr, fused=True)
        # DDP broadcasts the live parameters at construction. Adam's moments are not model parameters.
        if latest.is_file():
            saved = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            del saved
        local = _Rank(model, rows, rank)
        while command is not None:
            valid_targets, learning_rate = command
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            # Rank zero diagnoses failures on the original weights and aborts the whole run.
            if isfinite(local.backward(valid_targets).item()):
                optimizer.step()
            command = commands.recv()


class DistributedBatch:
    """Dispatch one host batch to disjoint rank slices, then run rank zero's backward."""

    def __init__(self, model: LanguageModel, rows: torch.Tensor, commands: list[Connection]):
        self.rows = rows
        self.local_batch_size = rows.size(2)
        self.commands = commands
        self.local = _Rank(model, rows, 0)

    def backward(self, batch: tuple[torch.Tensor, torch.Tensor], valid_targets: int, lr: float) -> torch.Tensor:
        """Reuse the shared staging buffer only after the previous global loss has been read."""
        for destination, source in zip(self.rows.unbind(1), batch, strict=True):
            destination.copy_(source.view_as(destination))
        for command in self.commands:
            command.send((valid_targets, lr))
        return self.local.backward(valid_targets)


@contextmanager
def distributed_batch(gpus: int, model: LanguageModel, config: PretrainSettings,
                      vocab_size: int, latest: Path) -> Iterator[DistributedBatch | None]:
    """Keep rank zero in the trainer process and stop all its peers on exit or failure."""
    if gpus == 1:
        yield None
        return
    # Only token IDs use shared host memory. No CUDA tensors or training callbacks cross the pipes.
    rows = torch.empty((gpus, 2, config.batch_size // gpus, config.model.context_length),
                       dtype=torch.long, device="cpu").share_memory_()
    with TemporaryDirectory() as directory, ExitStack() as pipes:
        rendezvous = (Path(directory) / "nccl").as_uri()
        readers, writers = [], []
        for _ in range(gpus - 1):
            reader, writer = mp.Pipe(duplex=False)
            readers.append(pipes.enter_context(reader))
            writers.append(pipes.enter_context(writer))
        peers = mp.spawn(_replica, args=(readers, rendezvous, rows, config, vocab_size, latest),
                         nprocs=gpus - 1, join=False)
        try:
            for reader in readers:
                reader.close()
            with _group(rendezvous, 0, gpus):
                try:
                    yield DistributedBatch(model, rows, writers)
                finally:
                    # Release waiting peers before rank zero tears down its communicator.
                    for writer in writers:
                        with suppress(BrokenPipeError):
                            writer.send(None)
            while not peers.join():
                pass  # ProcessContext.join waits for one or more ranks per call.
        except Exception:
            # Surface a peer's original traceback if it was the first process to fail.
            peers.join(timeout=0)
            raise
        finally:
            # A failed trainer may have left peers waiting for a command or a collective.
            for peer in peers.processes:
                if peer.is_alive():
                    peer.kill()
                peer.join()
