"""Single-host training worker. No Vast credentials, R2 key, or ability to rent another host."""

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread

from model_training.progress import TrainingStarted
import torch

from ..distributed import check_devices
from ..pretrain_checkpoint import BEST, LATEST
from ..pretraining import run_pretraining
from .protocol import ROOTS, send, settings
from .stream import RemoteRows
from .transfer import describe, download, upload


_RUN = Path("run")


def _stage(files: dict, training_bytes: int, stop: Event) -> None:
    """Stage the fixed inputs and restore files, reserving room for later training downloads."""
    size = training_bytes + sum(data["size"] for data in files.values())
    if shutil.disk_usage(".").free < size + 4_000_000_000:
        raise OSError("Insufficient free disk for data, weights and atomic checkpoint writes")
    with ThreadPoolExecutor(max_workers=12) as pool:
        pending = [pool.submit(download, Path(name), data, stop) for name, data in files.items()]
        try:
            for count, future in enumerate(as_completed(pending), 1):
                future.result()
                if count == 1 or count % 16 == 0 or count == len(files):
                    send(sys.stdout, "stage", done=count, total=len(files))
        finally:
            for future in pending:
                future.cancel()


class Channel:
    """Keep Stop responsive while the main thread is in PyTorch or waiting for an upload grant."""

    def __init__(self):
        self.stop = Event()
        self.commands = Queue()
        self.input = os.fdopen(os.dup(0), "r", encoding="utf-8")
        self.job = json.loads(self.input.readline())
        Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        """Loss of the controller must never leave an independent training loop running."""
        try:
            for line in self.input:
                command = json.loads(line)
                if command["kind"] == "stop":
                    self.stop.set()
                else:
                    self.receive(command)
        finally:
            self.stop.set()
            self.receive({"kind": "disconnected"})

    def receive(self, command: dict) -> None:
        """Route a decoded command to the corresponding operation."""
        self.commands.put(command)

    def expect(self, kind: str) -> dict:
        """Wait for the corresponding controller response, not an unbounded network stall."""
        try:
            message = self.commands.get(timeout=600 if "rank" in self.job else 300)
        except Empty:
            raise TimeoutError(f"Controller did not acknowledge {kind}") from None
        if message["kind"] != kind:
            raise ConnectionError(f"Lost controller while awaiting {kind}")
        return message


class CheckpointUploads:
    """Keep one immutable generation in flight, independent of training and shard downloads."""

    def __init__(self, channel: Channel, pool: ThreadPoolExecutor, directory: Path, *, run: Path = _RUN):
        self.channel = channel
        self.pool = pool
        self.directory = directory
        self.run = run
        self.pending: Future | None = None
        self.committed = channel.job["step"]
        best = run / BEST
        self.best_stamp = best.stat().st_mtime_ns if best.exists() else None

    def wait(self) -> None:
        """Drain the previous generation and propagate any failed upload or commit."""
        if self.pending is not None:
            self.committed = self.pending.result()
            self.pending = None

    def submit(self, step: int) -> None:
        """Pin the current files before the next atomic save can replace either path."""
        self.wait()
        best = self.run / BEST
        stamp = best.stat().st_mtime_ns if best.exists() else None
        names = [LATEST]
        if stamp != self.best_stamp and self.channel.job.get("rank", 0) == 0:
            names.append(BEST)
        for name in names:
            (self.directory / name).hardlink_to(self.run / name)
        self.best_stamp = stamp
        # This marker follows the matching metrics and precedes every later training report.
        send(sys.stdout, "snapshot", step=step)
        self.pending = self.pool.submit(self._publish, step, names)
        self.pending.add_done_callback(self._stop_on_error)

    def _stop_on_error(self, future: Future) -> None:
        """Stop at an update boundary rather than train without a working recovery path."""
        if future.exception() is not None:
            self.channel.stop.set()

    def _publish(self, step: int, names: list[str]) -> int:
        """Hash and transfer pinned files off the GPU thread; only a controller ACK commits."""
        files = {name: describe(self.directory / name) for name in names}
        send(sys.stdout, "checkpoint", step=step, files=files)
        puts = self.channel.expect("upload")["puts"]
        for name in names:
            upload(self.directory / name, puts[name], lambda: send(sys.stdout, "uploading"))
        send(sys.stdout, "uploaded", step=step)
        self.channel.expect("committed")
        for name in names:
            (self.directory / name).unlink()
        return step


def _train(channel: Channel, stream: RemoteRows, uploads: CheckpointUploads) -> None:
    """Use the same training graph, source schedule and validation as local training."""
    job = channel.job
    stop = channel.stop
    last_step = saved = job["step"]

    def report(point) -> None:
        """Permit only an explicit study boundary, never an implicit training ceiling."""
        nonlocal last_step
        last_step = point.step
        if isinstance(point, TrainingStarted):
            if last_step != job["step"]:
                raise ValueError("Restored optimizer step does not match the committed R2 manifest")
            send(sys.stdout, "started", step=last_step)
        else:
            send(sys.stdout, "metrics", step=last_step, metrics=point.metrics)
        if job["until"] is not None and last_step >= job["until"]:
            stop.set()

    def checkpoint(step: int) -> None:
        """Queue the first and every fifth periodic save. Flush any remaining save on Stop."""
        nonlocal saved
        saved = step
        if step == 1 or step % (5 * config.checkpoint_interval) == 0 or stop.is_set():
            uploads.submit(step)

    config = settings(global_batch=job["global_batch"], context_length=job["context_length"])
    run_pretraining(report, stop, **{key: Path("data") / root for key, root in ROOTS.items()},
                    run_dir=_RUN, config=config, generate_previews=False, on_checkpoint=checkpoint, stream=stream,
                    gpus=job["gpus"], log=logging.getLogger("waltzer"), sample_prompt=lambda: "", step_delay=lambda: 0.0)
    # Stop can arrive at a checkpoint boundary just after the regular save hook returned.
    uploads.wait()
    if saved != uploads.committed:
        uploads.submit(saved)
        uploads.wait()
    if stream.failure is not None:
        raise stream.failure
    send(sys.stdout, "stopped", step=uploads.committed)


def main() -> None:
    """Reserve stdout for the controller; send user-readable training logs to stderr."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    channel = Channel()
    gpus = channel.job["gpus"]
    if torch.cuda.device_count() != gpus or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Visible GPU count or native BF16 support does not match the contract")
    check_devices(gpus, channel.job["global_batch"])
    logging.info("Worker: %s × %s, PyTorch %s", gpus, torch.cuda.get_device_name(), torch.__version__)
    _RUN.mkdir(exist_ok=True)
    files = channel.job.pop("downloads")
    training = {path: item for path, item in files.items() if item.get("train")}
    startup = {path: item for path, item in files.items() if path not in training}
    try:
        _stage(startup, sum(item["size"] for item in training.values()), channel.stop)
    except InterruptedError:
        if not channel.stop.is_set():
            raise
        send(sys.stdout, "stopped", step=channel.job["step"])
        return
    with (TemporaryDirectory(dir=_RUN) as snapshot, ThreadPoolExecutor(max_workers=1) as uploader,
          ThreadPoolExecutor(max_workers=12) as downloads):
        try:
            stream = RemoteRows(channel.job["manifest"], training, channel.stop, downloads)
            _train(channel, stream, CheckpointUploads(channel, uploader, Path(snapshot)))
        finally:
            channel.stop.set()
            downloads.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
