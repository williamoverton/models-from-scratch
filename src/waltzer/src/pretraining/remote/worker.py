"""Single-purpose GPU process. No Vast credentials, R2 key, or ability to rent another host."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import sys
from threading import Event, Thread

from model_training.progress import TrainingStarted
import torch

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
        self.input = os.fdopen(os.dup(0), encoding="utf-8")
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
                    self.commands.put(command)
        finally:
            self.stop.set()
            self.commands.put({"kind": "disconnected"})

    def expect(self, kind: str) -> dict:
        """Wait for the corresponding controller response, not an unbounded network stall."""
        try:
            message = self.commands.get(timeout=300)
        except Empty:
            raise TimeoutError(f"Controller did not acknowledge {kind}") from None
        if message["kind"] != kind:
            raise ConnectionError(f"Lost controller while awaiting {kind}")
        return message


def _train(channel: Channel, stream: RemoteRows) -> None:
    """Use the same model, training graph, cursor, validation and checkpoint code as local training."""
    job = channel.job
    stop = channel.stop
    last_step = published = saved = job["step"]
    best = _RUN / BEST
    best_stamp = best.stat().st_mtime_ns if best.exists() else None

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

    def publish() -> None:
        """Never run another optimizer update until the complete save has been acknowledged."""
        nonlocal best_stamp, published
        files = {LATEST: describe(_RUN / LATEST)}
        if best.exists() and best.stat().st_mtime_ns != best_stamp:
            files[BEST] = describe(best)
        send(sys.stdout, "checkpoint", step=saved, files=files)
        puts = channel.expect("upload")["puts"]
        for name in files:
            upload(_RUN / name, puts[name], lambda: send(sys.stdout, "uploading"))
        send(sys.stdout, "uploaded", step=saved)
        channel.expect("committed")
        published = saved
        best_stamp = best.stat().st_mtime_ns if best.exists() else None

    def checkpoint(step: int) -> None:
        """Use frequent on-disk saves, and publish every fifth interval or on cooperative stop."""
        nonlocal saved
        saved = step
        if step == 1 or step % (5 * config.checkpoint_interval) == 0 or stop.is_set():
            publish()

    config = settings(job["model"])
    run_pretraining(report, stop, **{key: Path("data") / root for key, root in ROOTS.items()},
                    run_dir=_RUN, config=config, generate_previews=False, on_checkpoint=checkpoint, stream=stream,
                    log=logging.getLogger("waltzer"), sample_prompt=lambda: "", step_delay=lambda: 0.0)
    # Stop can arrive at a checkpoint boundary just after the regular save hook returned.
    if saved != published:
        publish()
    send(sys.stdout, "stopped", step=published)


def main() -> None:
    """Reserve stdout for the controller; send user-readable training logs to stderr."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    channel = Channel()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Expected exactly one CUDA GPU with native BF16")
    logging.info("Worker: %s, PyTorch %s", torch.cuda.get_device_name(), torch.__version__)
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
    with ThreadPoolExecutor(max_workers=12) as pool:
        try:
            _train(channel, RemoteRows(channel.job["manifest"], training, channel.stop, pool))
        finally:
            channel.stop.set()
            pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
