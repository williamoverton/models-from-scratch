"""Grow a pool of verified training windows on a disposable GPU host."""

from concurrent.futures import Future, ThreadPoolExecutor
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Event

import numpy as np

from ..pretrain_mix import MIX_COUNTS
from ..pretrain_packs import PackedSplit
from .protocol import send
from .transfer import download


class RemoteRows:
    """Shuffle files independently on each host. Only the trainer thread changes the row index."""

    def __init__(self, manifest: str, files: dict, stop: Event, pool: ThreadPoolExecutor):
        self.manifest_sha256 = manifest
        self.files = files
        self.stop = stop
        self.pool = pool
        self.rng = np.random.default_rng()
        self.ready: SimpleQueue[Future] = SimpleQueue()
        self.done = 0

    def _fetch(self, source: str, index: int) -> tuple[str, int]:
        """Expose a shard only after download has verified its size and SHA-256."""
        path = self.train[source].descriptors[index].path
        download(path, self.files[str(path.relative_to(Path.cwd()))], self.stop)
        return source, index

    def _accept(self, future: Future) -> None:
        """Surface transfer failures before sampling and append only complete memory maps."""
        try:
            source, index = future.result()
        except InterruptedError:
            if not self.stop.is_set():
                raise
            return
        self.train[source].open_shard(index, self.stop)
        self.done += 1
        if self.done == 1 or self.done % 16 == 0 or self.done == len(self.files):
            send(sys.stdout, "stage", training=True, done=self.done, total=len(self.files))

    def start(self, train: dict[str, PackedSplit]) -> bool:
        """Fetch one file per source first, then give more download slots to frequent sources."""
        self.train = train
        schedule = []
        for source, split in train.items():
            # A small final shard should be less likely to be the entire initial pool.
            sizes = np.array([shard.rows for shard in split.descriptors])
            order = self.rng.choice(len(sizes), size=len(sizes), replace=False, p=sizes / sizes.sum())
            for position, index in enumerate(order):
                schedule.append((position / MIX_COUNTS[source], source, index))
        for _, source, index in sorted(schedule):
            self.pool.submit(self._fetch, source, index).add_done_callback(self.ready.put)

        while not all(train.values()):
            if self.stop.is_set():
                return False
            try:
                self._accept(self.ready.get(timeout=0.25))
            except Empty:
                continue
        logging.info("All sources ready with %d/%d training shards. Sampling verified windows at random.",
                     self.done, len(self.files))
        return not self.stop.is_set()

    def sample(self, source: str, count: int) -> np.ndarray:
        """Draw uniformly across available windows, not equally across differently sized files."""
        while self.done < len(self.files) and not self.ready.empty():
            self._accept(self.ready.get_nowait())
        return self.rng.integers(len(self.train[source]), size=count)
