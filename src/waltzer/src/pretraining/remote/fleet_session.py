"""Merge independent Waltzer replicas, count their work and publish only complete rounds."""

from collections.abc import Callable
from contextlib import closing, ExitStack
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from uuid import uuid4

from model_training.history import MetricsHistory

from ..pretrain_checkpoint import BEST, LATEST
from .fleet_channels import FleetChannels, Peer
from .protocol import HISTORY
from .session import _record
from .storage import RunStore, backup_history, replica_file
from .transport import Connection


class Exchange:
    """Gather local changes once per host; release the barrier only for identical means."""

    def __init__(self, store: RunStore, peers: list[Peer], numel: int):
        self.store, self.peers, self.numel = store, peers, numel
        self.leaders = {}
        for rank, peer in enumerate(peers):
            self.leaders.setdefault(peer.slot, rank)
        self.items = {}
        self.ready = set()
        self.reduced = {}

    def receive(self, rank: int, step: int, message: dict) -> str | None:
        """Sign only the worker's own PUT, and grant remote reads only to host leaders."""
        peer, kind = self.peers[rank], message["kind"]
        remote = len(self.leaders) > 1
        if kind == "delta" and rank not in self.items:
            data = message["description"]
            if data["size"] != 2 * self.numel or not re.fullmatch("[a-f0-9]{64}", data["sha256"]):
                raise ValueError("Invalid FP16 contribution")
            if remote:
                self.items[rank], put = self.store.share_delta(rank, data, self.numel)
                peer.send("put_delta", step=step, put=put)
                return None
            self.items[rank] = data
        elif kind == "sharing" and remote and rank in self.items and rank not in self.ready:
            return None
        elif kind == "reduced" and len(self.ready) == len(self.peers) and rank == self.leaders[peer.slot]:
            digest = message["digest"]
            if rank in self.reduced or not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("Invalid reduction acknowledgement")
            self.reduced[rank] = digest
            peer.waiting = True
            if len(self.reduced) != len(self.leaders):
                return None
            if len(set(self.reduced.values())) != 1:
                raise ValueError("Hosts disagree on the DiLoCo mean")
            return digest
        elif kind != "shared" or not remote or rank not in self.items or rank in self.ready:
            raise ValueError("Unexpected or duplicate DiLoCo contribution")

        peer.waiting = True
        self.ready.add(rank)
        if len(self.ready) == len(self.peers):
            for slot, leader in self.leaders.items():
                items = []
                for i, source in enumerate(self.peers):
                    item = self.items[i]
                    if source.slot == slot:
                        items.append({"size": item["size"], "sha256": item["sha256"]})
                    else:
                        items.append(self.store.bucket.get(item))
                self.peers[leader].send("reduce", step=step, items=items)
        return None

    def finish(self) -> None:
        """All hosts have a verified local mean. Reclaim round objects while trainers work."""
        if len(self.leaders) > 1:
            for item in self.items.values():
                self.store.discard_delta(item)
        self.items.clear()
        self.ready.clear()
        self.reduced.clear()


class Publication:
    """One in-flight generation holds every rank's optimizer and a single frozen history."""

    def __init__(self, store: RunStore, peers: list[Peer], history: Path, snapshot: Path, log):
        self.store, self.peers = store, peers
        self.history, self.snapshot = history, snapshot
        self.log = log
        self.step = None
        self.pinned = set()
        self.uploaded = set()
        self.descriptions = {}
        self.files = None

    def receive(self, rank: int, step: int, message: dict, reported: int) -> None:
        """The last pin follows all reports for this step and precedes any later aggregate."""
        kind = message["kind"]
        if self.step is None:
            if kind != "snapshot" or step <= self.store.state["step"]:
                raise ValueError("Unexpected fleet publication")
            self.step = step
        if step != self.step:
            raise ValueError("Mixed fleet checkpoint steps")
        name = replica_file(rank)
        if kind == "snapshot" and rank not in self.pinned:
            self.pinned.add(rank)
            if len(self.pinned) == len(self.peers):
                if reported != step:
                    raise ValueError("Cannot publish weights ahead of aggregate metrics")
                backup_history(self.history, self.snapshot)
        elif kind == "checkpoint" and rank in self.pinned and name not in self.descriptions:
            files = message["files"]
            if set(files) != {LATEST} and not (rank == 0 and set(files) == {LATEST, BEST}):
                raise ValueError("Unexpected replica checkpoint files")
            self.descriptions[name] = files[LATEST]
            if BEST in files:
                self.descriptions[BEST] = files[BEST]
            if len(self.descriptions) - (BEST in self.descriptions) == len(self.peers):
                self.files, puts = self.store.begin(step, self.descriptions)
                size = sum(item["size"] for item in self.descriptions.values())
                self.log.info("Publishing update %d for %d replicas (%.1f MB)", step, len(self.peers), size / 1e6)
                for index, peer in enumerate(self.peers):
                    grant = {LATEST: puts[replica_file(index)]}
                    if index == 0 and BEST in puts:
                        grant[BEST] = puts[BEST]
                    peer.send("upload", puts=grant)
        elif kind == "uploaded" and self.files is not None and rank not in self.uploaded:
            self.uploaded.add(rank)
            if len(self.uploaded) == len(self.peers):
                self.store.commit(step, self.files, self.snapshot)
                self.log.info("R2 committed update %d with all optimizers and metrics", step)
                for peer in self.peers:
                    peer.send("committed")
                self.step = self.files = None
                self.pinned.clear()
                self.descriptions.clear()
                self.uploaded.clear()
        else:
            raise ValueError("Out-of-order fleet publication")


class Rounds:
    """Keep the merge barrier distinct from the asynchronous checkpoint barrier."""

    def __init__(self, store: RunStore, peers: list[Peer], history: MetricsHistory, stop: Event, until: int | None,
                 reserve_next: Callable[[bool], bool], log, numel: int):
        self.peers, self.history, self.log = peers, history, log
        self.stop, self.until, self.reserve_next = stop, until, reserve_next
        spec = store.state["recipe"]
        self.interval = spec["diloco"]["interval"]
        self.period = spec["settings"]["checkpoint_interval"]
        self.positions = spec["settings"]["batch_size"] * spec["settings"]["model"]["context_length"]
        self.merged = self.reported = store.state["step"]
        self.tokens = int(history.latest().get("completed tokens", (0, 0))[1])
        self.joins = {}
        self.exchange = Exchange(store, peers, numel)
        self.metrics = {}
        self.final = False

    def join(self, rank: int, step: int, digest: str) -> None:
        """Reject divergent initial weights or momentum before any GPU starts training."""
        if rank in self.joins or step != self.merged or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid replica join")
        self.joins[rank] = digest
        self.peers[rank].waiting = True
        if len(self.joins) == len(self.peers):
            if len(set(self.joins.values())) != 1:
                raise ValueError("Replicas disagree on initial weights or outer momentum")
            self.log.info("All %d replicas share weights and momentum at update %d (%s)", len(self.peers), step, digest[:12])
            self.history.resume(step)
            self.started = monotonic()
            for peer in self.peers:
                peer.send("go")

    def merge(self, rank: int, step: int, message: dict) -> None:
        """Never mix stale, partial or duplicate contributions. Stop is a group decision."""
        if (self.final or len(self.joins) != len(self.peers) or step != self.merged + self.interval
                or (self.merged != self.reported and rank not in self.metrics)):
            raise ValueError("Unexpected DiLoCo round")
        digest = self.exchange.receive(rank, step, message)
        if digest is None:
            return
        self.merged = step
        self.final = self.stop.is_set() or step == self.until
        if not self.final and not self.reserve_next(step == self.interval or step % self.period == 0):
            self.log.info("Stopping before the next round would use the final save allowance")
            self.final = True
        for peer in self.peers:
            peer.send("mean", step=step, digest=digest, final=self.final)
        self.exchange.finish()

    def record(self, rank: int, step: int, metrics: dict) -> None:
        """Report wall throughput including waits; never add repeated validation examples."""
        if (step != self.merged or step <= self.reported or rank in self.metrics
                or not {"completed tokens", "loss", "tokens/s", "learning rate", "overflow skips", "merge seconds"} <= metrics.keys()
                or any(type(v) not in (float, int) or not isfinite(v) for v in metrics.values())):
            raise ValueError("Unexpected replica metrics")
        self.metrics[rank] = metrics
        n = len(self.peers)
        if len(self.metrics) != n:
            return
        now = monotonic()
        reports = self.metrics.values()
        tokens = sum(m["completed tokens"] for m in reports)
        if tokens - self.tokens != self.interval * self.positions * n:
            raise ValueError("Invalid aggregate target count")
        # Rank zero supplies fixed-set validation and best weights. AdamW batches have equal size.
        merged = {**self.metrics[0], "completed tokens": tokens, "loss": sum(m["loss"] for m in reports) / n,
                  "overflow skips": sum(m["overflow skips"] for m in reports),
                  "tokens/s": (tokens - self.tokens) / (now - self.started),
                  "merge seconds": max(m["merge seconds"] for m in reports),
                  "replicas": n, "local updates": step * n}
        for i, report in self.metrics.items():
            merged[f"rank {i} tokens/s"] = report["tokens/s"]
            merged[f"rank {i} loss"] = report["loss"]
        _record(self.history, step, merged)
        self.log.info("Merged update %d · loss %.4f · %d scored tokens · %.0f tokens/s wall · %.1fs longest exchange",
                      step, merged["loss"], tokens, merged["tokens/s"], merged["merge seconds"])
        self.reported, self.tokens, self.started = step, tokens, now
        self.metrics.clear()


def follow(channels: FleetChannels, hosts: list[tuple[Connection, int]], store: RunStore, directory: Path,
           numel: int, until: int | None, stop: Event, reserve_next: Callable[[bool], bool]) -> None:
    """Train all ranks from one committed generation until every final upload is acknowledged."""
    path = directory / HISTORY
    with closing(MetricsHistory(path)) as history, ExitStack() as stack, TemporaryDirectory(dir=directory) as temp:
        history.resume(store.state["step"])
        # Roll back provisional points before spending time looking for a replacement.
        stack.callback(lambda: history.resume(store.state["step"]))
        peers = channels.launch(stack, hosts, stop)
        if not peers:
            return
        spec = store.state["recipe"]
        ranks = {peer: rank for rank, peer in enumerate(peers)}
        devices = [device for _, count in hosts for device in range(count)]
        rounds = Rounds(store, peers, history, stop, until, reserve_next, channels.log, numel)
        saves = Publication(store, peers, path, Path(temp) / HISTORY, channels.log)
        exchange = uuid4().hex
        for peer, rank in ranks.items():
            peer.send("start", rank=rank, device=devices[rank], step=rounds.merged,
                      context_length=spec["settings"]["model"]["context_length"],
                      batch_per_gpu=spec["settings"]["batch_size"],
                      interval=rounds.interval, manifest=spec["pack"].rsplit("/", 1)[1], numel=numel,
                      exchange=exchange, hosts=len(hosts), downloads=store.replica_downloads(rank))
        stopped = set()
        while ranks:
            event = channels.receive(ranks)
            if event is None:
                if stop.is_set() and len(rounds.joins) < len(peers):
                    return
                continue
            rank, message = event
            kind, step = message["kind"], message.get("step")
            if kind == "eof" and rank in stopped:
                del ranks[peers[rank]]
            elif rank in stopped:
                raise ValueError("Unexpected event after replica Stop")
            elif kind == "stage" and rank not in rounds.joins:
                channels.log.info("Rank %d restored %d/%d files", rank, message["done"], message["total"])
            elif kind == "uploading" and saves.files is not None:
                continue
            elif type(step) is not int:
                raise ValueError(f"Missing update from rank {rank}")
            elif kind == "joined":
                rounds.join(rank, step, message["digest"])
            elif kind == "progress" and rank in rounds.joins and rounds.merged < step < rounds.merged + rounds.interval:
                continue
            elif kind in {"delta", "sharing", "shared", "reduced"}:
                rounds.merge(rank, step, message)
            elif kind == "metrics":
                rounds.record(rank, step, message["metrics"])
            elif kind in ("snapshot", "checkpoint", "uploaded"):
                saves.receive(rank, step, message, rounds.reported)
            elif kind == "stopped" and rounds.final and step == store.state["step"] == rounds.merged:
                stopped.add(rank)
            else:
                raise ValueError(f"Unexpected event from rank {rank} at update {step}")
