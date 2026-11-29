"""Share atomic checkpoint replacement and run-directory locks across trainers."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@contextmanager
def lock_run(directory: Path):
    """Prevent cooperating dashboard processes from training into the same directory."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another training worker is using run directory {directory}.") from error
        yield
    finally:
        os.close(fd)


def atomic_save(path: Path, payload: dict) -> None:
    """Replace a checkpoint only after its complete payload has been written."""
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
            temp = Path(output.name)
            torch.save(payload, output)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
