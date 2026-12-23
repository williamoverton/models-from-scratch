"""One fleet GPU: local AdamW steps, a private optimizer checkpoint and a shared outer update."""

from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from model_training.progress import TrainingStarted
import torch

from ..pretraining import run_pretraining
from .diloco import DiLoCo
from .protocol import ROOTS, send, settings
from .reduction import HostReduction
from .stream import SharedRows
from .transfer import upload
from .worker import Channel, CheckpointUploads, _stage


class ReplicaChannel(Channel):
    """Keep merge responses separate from background checkpoint acknowledgements."""

    def __init__(self) -> None:
        self.barrier = Queue()
        super().__init__()

    def receive(self, command: dict) -> None:
        """Keep the active round and the previous checkpoint on independent queues."""
        if command["kind"] in {"go", "put_delta", "reduce", "mean", "disconnected"}:
            self.barrier.put(command)
        if command["kind"] in {"upload", "committed", "disconnected"}:
            super().receive(command)

    def _wait(self, kind: str, step: int | None = None) -> dict:
        """The controller times active work. A quick rank can wait for a slow one."""
        while not self.stop.is_set():
            try:
                command = self.barrier.get(timeout=1)
            except Empty:
                continue
            if command["kind"] != kind or command.get("step") != step:
                raise ConnectionError(f"Missing or stale DiLoCo {kind}")
            return command
        raise ConnectionError(f"Replica interrupted while awaiting {kind}")

    def start(self, step: int, digest: str, numel: int) -> None:
        """Wait for every rank to confirm the same weights, momentum and update."""
        if step != self.job["step"] or numel != self.job["numel"]:
            raise ValueError("Restored replica differs from the requested model or step")
        send(sys.stdout, "joined", step=step, digest=digest)
        self._wait("go")

    def exchange(self, step: int, delta: torch.Tensor) -> torch.Tensor:
        """Only stop after receiving the same final direction as every other replica."""
        if self.stop.is_set():
            raise ConnectionError("Replica interrupted before a synchronized merge")
        started = monotonic()
        with TemporaryDirectory(dir=".") as scratch:
            local = HostReduction(self.job, Path(scratch), self.stop)
            try:
                send(sys.stdout, "delta", step=step, description=local.stage(delta.numpy()))
                if self.job["hosts"] > 1:
                    grant = self._wait("put_delta", step)
                    upload(local.delta, grant["put"], lambda: send(sys.stdout, "sharing", step=step))
                    send(sys.stdout, "shared", step=step)
                if self.job["device"] == 0:
                    items = self._wait("reduce", step)["items"]
                    send(sys.stdout, "reduced", step=step, digest=local.reduce(items))
                response = self._wait("mean", step)
                mean = torch.from_numpy(local.read_mean(response["digest"]))
            finally:
                local.cleanup()
        self.merge_seconds = monotonic() - started
        if response["final"]:
            self.stop.set()
        return mean


def _train(channel: ReplicaChannel, run: Path, uploads: CheckpointUploads) -> None:
    """Publish one aligned generation at the first merge, periodically, and on Stop."""
    job = channel.job
    interval = job["interval"]
    config = settings(interval, global_batch=job["batch_per_gpu"], context_length=job["context_length"])

    def report(point) -> None:
        """Keep provisional progress out of the persistent aggregate history."""
        if isinstance(point, TrainingStarted):
            return
        if "loss" not in point.metrics:
            send(sys.stdout, "progress", step=point.step)
        else:
            send(sys.stdout, "metrics", step=point.step, metrics={**point.metrics, "merge seconds": channel.merge_seconds})

    def checkpoint(step: int) -> None:
        """Only publish complete merge points, including the first and last."""
        if step == interval or step % config.checkpoint_interval == 0 or channel.stop.is_set():
            uploads.submit(step)

    try:
        run_pretraining(report, channel.stop, **{key: Path("data") / root for key, root in ROOTS.items()},
                        run_dir=run, config=config, generate_previews=False, on_checkpoint=checkpoint,
                        stream=SharedRows(job["manifest"], channel.stop),
                        rounds=DiLoCo(interval, channel.exchange, channel.start),
                        log=logging.getLogger("waltzer"), sample_prompt=lambda: "", step_delay=lambda: 0.0)
    finally:
        # An upload failure also interrupts training. Surface its original cause.
        uploads.wait()
    send(sys.stdout, "stopped", step=uploads.committed)


def main() -> None:
    """Select one visible card before CUDA initializes, preserving any container device mapping."""
    channel = ReplicaChannel()
    job = channel.job
    device = job["device"]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices.split(",")[device] if devices else str(device)
    logging.basicConfig(level=logging.INFO, format=f"Rank {job['rank']} · %(message)s")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Replica needs exactly one native BF16 GPU")
    logging.info("Device %d: %s, PyTorch %s", device, torch.cuda.get_device_name(), torch.__version__)
    # A surviving host can restart from a committed generation without reusing provisional files.
    with TemporaryDirectory(prefix=f"rank-{job['rank']}-", dir=".") as scratch:
        run = Path(scratch)
        _stage({str(run / name): item for name, item in job.pop("downloads").items()}, 0, channel.stop)
        with TemporaryDirectory(dir=run) as snapshot, ThreadPoolExecutor(max_workers=1) as pool:
            _train(channel, run, CheckpointUploads(channel, pool, Path(snapshot), run=run))


if __name__ == "__main__":
    main()
