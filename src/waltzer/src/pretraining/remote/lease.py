"""Independent Linux lease guard: release the exact labelled rental if its controller dies."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
from time import monotonic, sleep, time
from uuid import uuid4

from .vast import destroy_owned


RECEIPT = "lease"
STOP = "stop"
PENDING = "creating"


def owner(directory: Path) -> str:
    """Never interpret an arbitrary filename or a user-provided Vast label as ownership."""
    label = (directory / RECEIPT).read_text().strip()
    if not re.fullmatch(r"waltzer-[0-9a-f]{32}", label):
        raise ValueError("Invalid saved lease label")
    return label


def cleanup(directory: Path, label: str) -> None:
    """Confirm removal before releasing the R2 writer or forgetting the receipt."""
    receipt = directory / RECEIPT
    if not receipt.exists() or owner(directory) != label:
        return
    pending = directory / PENDING
    if pending.exists():
        # A timed-out creation may not have appeared in inventory yet. Keep the
        # guard and lease until it is visible or the reconciliation window closes.
        until = pending.stat().st_mtime + 120
        # Seeing an earlier fleet contract says nothing about a later, ambiguous create.
        fleet = pending.read_text() == "fleet"
        while time() < until:
            if destroy_owned(label) and not fleet:
                break
            sleep(min(10, max(0, until - time())))
        pending.unlink(missing_ok=True)
    destroy_owned(label)
    from model_training.history import MetricsHistory
    from .protocol import HISTORY
    from .storage import Bucket, RunStore

    store = RunStore(Bucket(), directory.name)
    if store.state["owner"] == label:
        # Include worker crashes, failed writes and death of the controller itself.
        if (directory / HISTORY).exists():
            with closing(MetricsHistory(directory / HISTORY)) as history:
                history.resume(store.state["step"])
        store.prune()
        store.release(label)
    if receipt.exists() and owner(directory) == label:
        receipt.unlink(missing_ok=True)


@contextmanager
def guard(directory: Path, minutes: int):
    """Require a separate, time-bounded user service before permitting a billable create."""
    label = "waltzer-" + uuid4().hex
    receipt = directory / RECEIPT
    if receipt.exists():
        raise RuntimeError("Outstanding lease: use cleanup before resuming")
    (directory / STOP).unlink(missing_ok=True)
    with receipt.open("x") as stream:
        stream.write(label)
    deadline = monotonic() + minutes * 60
    try:
        subprocess.run([
            "systemd-run", "--user", "--quiet", "--collect", "--service-type=notify", f"--unit={label}",
            "--property=TimeoutStartSec=10s", "--property=Restart=on-failure", "--property=RestartSec=15s",
            "--setenv=PATH",
            sys.executable, "-m", __name__, str(directory.resolve()), label, str(os.getpid()), str(deadline),
        ], check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        receipt.unlink(missing_ok=True)
        raise
    try:
        yield label, deadline
    finally:
        cleanup(directory, label)


def _watch(directory: Path, label: str, pid: int, deadline: float) -> None:
    """A pidfd becomes readable on exit, even for SIGKILL and without a polling loop."""
    if not (directory / RECEIPT).exists() or owner(directory) != label:
        return
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        fd = None
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.sendto(b"READY=1", os.environ["NOTIFY_SOCKET"].replace("@", "\0", 1))
    if fd is not None:
        try:
            select.select([fd], [], [], max(0.0, deadline - monotonic()))
        finally:
            os.close(fd)
    cleanup(directory, label)


if __name__ == "__main__":
    _watch(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
