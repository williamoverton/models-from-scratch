"""Grow a pool of verified training windows on a disposable GPU host."""

from concurrent.futures import Future, ThreadPoolExecutor
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Event
from typing import TextIO

import numpy as np

from ..pretrain_mix import MIX_COUNTS
from ..pretrain_packs import PackedSplit
from .protocol import send
from .transfer import InterruptedDownload, download


def journal_path(manifest: str) -> Path:
    """Descriptor indices are meaningful only for this verified set of manifests."""
    return Path("data") / f"{manifest}.ready"


class RemoteRows:
    """Shuffle files independently on each host. Only the trainer thread changes the row index."""

    def __init__(self, manifest: str, files: dict, stop: Event, pool: ThreadPoolExecutor, *,
                 journal: TextIO | None = None):
        self.journal = journal
        self.manifest_sha256 = manifest
        self.files = files
        self.stop = stop
        self.pool = pool
        self.rng = np.random.default_rng()
        self.ready: SimpleQueue[Future] = SimpleQueue()
        self.done = 0
        self.failure: InterruptedDownload | None = None

    def _fetch(self, source: str, index: int) -> tuple[str, int]:
        """Expose a shard only after download has verified its size and SHA-256."""
        path = self.train[source].descriptors[index].path
        download(path, self.files[str(path.relative_to(Path.cwd()))], self.stop)
        return source, index

    def _accept(self, future: Future) -> None:
        """Surface transfer failures before sampling and admit only verified shards."""
        try:
            source, index = future.result()
        except InterruptedError:
            if not self.stop.is_set():
                raise
            return
        if not self.train[source].open_shard(index, self.stop):
            return
        if self.journal is not None:
            self.journal.write(f"{source} {index}\n")
            self.journal.flush()
        self.done += 1
        if self.done == 1 or self.done % 128 == 0 or self.done == len(self.files):
            send(sys.stdout, "stage", training=True, done=self.done, total=len(self.files))

    def _wait_one(self) -> bool:
        while not self.stop.is_set():
            try:
                future = self.ready.get(timeout=0.25)
            except Empty:
                continue
            self._accept(future)
            return not self.stop.is_set()
        return False

    def finish(self) -> bool:
        """Keep staging after initial readiness without depending on any trainer."""
        while self.done < len(self.files):
            if not self._wait_one():
                return False
        return not self.stop.is_set()

    def start(self, train: dict[str, PackedSplit]) -> bool:
        """Fetch one file per source first, then give more download slots to frequent sources."""
        self.train = train
        schedule = []
        for source, split in train.items():
            # A small final shard should be less likely to be the entire initial pool.
            sizes = np.array([shard.rows for shard in split.descriptors])
            order = self.rng.choice(len(sizes), size=len(sizes), replace=False, p=sizes / sizes.sum())
            self.pool.submit(self._fetch, source, order[0]).add_done_callback(self.ready.put)
            for position, index in enumerate(order[1:], 1):
                schedule.append((position / MIX_COUNTS[source], source, index))

        # Don't let background downloads compete with the last source needed to start.
        while not all(train.values()):
            if not self._wait_one():
                return False
        logging.info("All sources ready with %d/%d training shards. Sampling verified windows at random.",
                     self.done, len(self.files))
        for _, source, index in sorted(schedule):
            self.pool.submit(self._fetch, source, index).add_done_callback(self.ready.put)
        return not self.stop.is_set()

    def sample(self, source: str, count: int) -> np.ndarray | None:
        """Draw from verified windows or stop for a checkpoint after exhausted GET retries."""
        while self.done < len(self.files) and not self.ready.empty():
            try:
                self._accept(self.ready.get_nowait())
            except InterruptedDownload as error:
                logging.error("%s; saving the last completed update", error)
                self.failure = error
                self.stop.set()
                return None
        return self.rng.integers(len(self.train[source]), size=count)


class SharedRows:
    """Each GPU tails the host's verified shard journal from its own trainer thread."""

    def __init__(self, manifest: str, stop: Event):
        self.manifest_sha256 = manifest
        self.stop = stop
        self.rng = np.random.default_rng()

    def start(self, train: dict[str, PackedSplit]) -> bool:
        """The controller launches GPU workers only after the stager has flushed every source."""
        if self.stop.is_set():
            return False
        self.train = train
        self.remaining = sum(len(split.descriptors) for split in train.values())
        self.journal = journal_path(self.manifest_sha256).open("rb")
        self._refresh()
        if self.stop.is_set():
            return False
        if not all(train.values()):
            raise ValueError("Shared training pool is missing an initial shard for a source")
        return True

    def _refresh(self) -> None:
        while self.remaining and not self.stop.is_set():
            line = self.journal.readline()
            if not line:
                return
            if not line.endswith(b"\n"):
                # A concurrent append is not yet a complete record.
                self.journal.seek(-len(line), 1)
                return
            source, index = line.split()
            self.train[source.decode()].open_shard(int(index), self.stop)
            self.remaining -= 1
        self.journal.close()

    def sample(self, source: str, count: int) -> np.ndarray:
        if self.remaining:
            self._refresh()
        return self.rng.integers(len(self.train[source]), size=count)
