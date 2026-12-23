"""One rank-ordered CPU reduction per host, with a single shared mean inode."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import UUID

import numpy as np

from .transfer import describe, download


def _read(path: Path, numel: int, digest: str | None) -> np.ndarray:
    """Remote files have already been hashed by download; hash local files as read."""
    with path.open("rb") as source:
        vector = np.fromfile(source, dtype="<f2", count=numel)
        if vector.size != numel or source.read(1):
            raise ValueError("Incorrect DiLoCo vector length")
    if digest is not None and sha256(vector).hexdigest() != digest:
        raise ValueError("DiLoCo vector digest mismatch")
    if not np.isfinite(vector).all():
        raise FloatingPointError("Non-finite DiLoCo vector")
    return vector


class HostReduction:
    """Only the controller's mean barrier permits ranks to reuse their delta slots."""

    def __init__(self, job: dict, scratch: Path, stop: Event):
        self.session = UUID(hex=job["exchange"]).hex
        self.rank = job["rank"]
        self.numel = job["numel"]
        self.scratch = scratch
        self.stop = stop
        self.delta = self._slot("delta", self.rank)
        self.mean = self._slot("mean", self.rank)

    def _slot(self, kind: str, rank: int) -> Path:
        """Keep the files of a restarted session separate from earlier workers."""
        return Path(f".{self.session}-{kind}-{rank}")

    def stage(self, vector: np.ndarray) -> dict:
        """Publish a complete local change before requesting a remote grant."""
        if vector.dtype != "<f2" or vector.shape != (self.numel,) or not vector.flags.c_contiguous:
            raise ValueError("Expected a flat contiguous FP16 delta")
        temporary = self.scratch / "delta"
        vector.tofile(temporary)
        temporary.replace(self.delta)
        return describe(self.delta)

    def reduce(self, items: list[dict]) -> str:
        """Download each remote change once and sum in global rank order, not arrival order."""
        if not items or any(item["size"] != 2 * self.numel for item in items):
            raise ValueError("Invalid DiLoCo reduction sizes")
        total = np.zeros(self.numel, dtype=np.float32)
        with TemporaryDirectory(dir=self.scratch) as directory, ThreadPoolExecutor(max_workers=4) as pool:
            remote = {rank: pool.submit(download, Path(directory) / str(rank), item, self.stop)
                      for rank, item in enumerate(items) if "url" in item}
            for rank, item in enumerate(items):
                if rank in remote:
                    remote[rank].result()
                    path = Path(directory) / str(rank)
                    total += _read(path, self.numel, None)
                    path.unlink()
                else:
                    total += _read(self._slot("delta", rank), self.numel, item["sha256"])
            total /= len(items)
            mean = total.astype("<f2")
            if not np.isfinite(mean).all():
                raise FloatingPointError("Non-finite DiLoCo mean")
            path = Path(directory) / "mean"
            mean.tofile(path)
            # Each reader owns one link, so a fast leader cannot unlink a sibling's input.
            for rank in range(len(items)):
                if rank not in remote:
                    self._slot("mean", rank).hardlink_to(path)
            return sha256(mean).hexdigest()

    def read_mean(self, digest: str) -> np.ndarray:
        """Accept only the exact average acknowledged by every machine."""
        return _read(self.mean, self.numel, digest)

    def cleanup(self) -> None:
        """Release this rank's own links regardless of the state of its siblings."""
        self.delta.unlink(missing_ok=True)
        self.mean.unlink(missing_ok=True)
