"""Bridge one SSH channel to local training history and an atomic R2 checkpoint."""

from contextlib import closing
import json
import logging
from math import isfinite
from pathlib import Path
from queue import Empty, Queue
import re
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

from model_training.history import MetricsHistory
from model_training.progress import TrainingProgress

from .protocol import HISTORY, send
from .storage import RunStore, backup_history
from .transport import Connection, Interrupted


def _events(pipe, queue: Queue) -> None:
    """Limit messages from a rented machine and distinguish EOF from inactivity."""
    try:
        while line := pipe.readline(65536):
            queue.put(line)
            if not line.endswith("\n"):
                break
    finally:
        queue.put(None)


def _logs(pipe, log: logging.Logger) -> None:
    """Remove terminal controls and bearer URLs from remote diagnostics."""
    while line := pipe.readline(8192):
        text = re.sub(r"https?://\S+", "[URL]", line.strip())
        if text:
            log.info("GPU: %s", "".join(c for c in text if c.isprintable()))


def _record(history: MetricsHistory, step: int, metrics: dict) -> None:
    """Keep every finite scalar including sparse per-source validation and loop telemetry."""
    if (not metrics or "completed tokens" not in metrics or
            any(not name.isprintable() or len(name) > 128 or type(value) not in (float, int) or not isfinite(value)
                for name, value in metrics.items())):
        raise ValueError("Invalid worker metrics")
    history.record(TrainingProgress(step, None, metrics))


def follow(connection: Connection, store: RunStore, directory: Path, pack: dict, until: int | None,
           stop: Event, log: logging.Logger, reserve_upload, *, gpus: int) -> None:
    """An orderly stop requires a matching durable step, not just a clean SSH exit."""
    events = Queue(maxsize=128)
    path = directory / HISTORY
    with (TemporaryDirectory(dir=directory) as scratch, closing(MetricsHistory(path)) as history,
          connection.start() as process):
        snapshot = Path(scratch) / HISTORY
        Thread(target=_events, args=(process.stdout, events), daemon=True).start()
        errors = Thread(target=_logs, args=(process.stderr, log), daemon=True)
        errors.start()
        try:
            last = store.state["step"]
            spec = store.state["recipe"]
            send(process.stdin, "start", step=last, until=until, gpus=gpus, global_batch=spec["settings"]["batch_size"],
                 context_length=spec["settings"]["model"]["context_length"],
                 manifest=spec["pack"].rsplit("/", 1)[1], downloads=store.downloads(pack))
            started = stopping = stopped = False
            snapshot_step = None
            pending = None
            activity = monotonic()
            while True:
                if stop.is_set() and not stopping and not stopped:
                    send(process.stdin, "stop")
                    stopping = True
                    log.info("Stop requested; waiting for the last completed update to reach R2")
                try:
                    line = events.get(timeout=1)
                except Empty:
                    if monotonic() - activity > 360:
                        raise Interrupted("No worker progress for six minutes")
                    continue
                if line is None:
                    break
                activity = monotonic()
                if not line.endswith("\n"):
                    if len(line) >= 65536:
                        raise ValueError("Oversized worker event")
                    raise Interrupted("Truncated SSH event")
                event = json.loads(line)
                kind = event["kind"]
                step = event.get("step")
                if stopped:
                    raise ValueError("Unexpected worker event after Stop")
                if kind == "uploading" and pending is not None:
                    continue
                if kind == "stage":
                    group = "training shards" if event.get("training") else "startup files"
                    log.info("Verified %d/%d %s on the GPU host", event["done"], event["total"], group)
                elif kind == "started" and not started and step == last:
                    history.resume(step)
                    started = True
                    log.info("Training from durable update %d", step)
                elif kind == "metrics" and started and type(step) is int and step >= last:
                    _record(history, step, event["metrics"])
                    last = step
                elif kind == "snapshot" and started and snapshot_step is None and type(step) is int and step == last:
                    # Later reports stay live on the dashboard but must never enter this generation.
                    backup_history(path, snapshot)
                    snapshot_step = step
                elif (kind == "checkpoint" and snapshot_step is not None and type(step) is int
                      and step == snapshot_step and pending is None):
                    pending, puts = store.begin(snapshot_step, event["files"])
                    amount = sum(data["size"] for data in event["files"].values())
                    if not reserve_upload(amount):
                        stop.set()
                    log.info("Publishing update %d (%.1f MB)", step, amount / 1e6)
                    send(process.stdin, "upload", puts=puts)
                elif kind == "uploaded" and pending is not None and type(step) is int and step == snapshot_step:
                    store.commit(step, pending, snapshot)
                    pending = None
                    snapshot_step = None
                    log.info("R2 committed update %d with metrics", step)
                    send(process.stdin, "committed")
                elif kind == "stopped" and snapshot_step is None and step == last == store.state["step"]:
                    stopped = True
                else:
                    raise ValueError("Worker event inconsistent with the active checkpoint")
            code = process.wait(timeout=15)
            errors.join(timeout=2)
            if code == 255 or code < 0:
                raise Interrupted(f"Lost SSH worker (exit {code})")
            if code or not stopped:
                raise RuntimeError(f"Worker exited without a clean stop (exit {code}); see training.log")
        except BrokenPipeError:
            raise Interrupted("Lost worker command channel") from None
        finally:
            if process.poll() is None:
                process.kill()
