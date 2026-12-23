"""Keep one JSON control channel per trainer and downloader, never relay model weights."""

from contextlib import closing, ExitStack, suppress
import json
import logging
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

from .protocol import send
from .session import _logs
from .transport import Connection, Interrupted


class LostHost(Interrupted):
    """Identify the single host whose SSH transport failed, never a training exception."""

    def __init__(self, slot: int, reason: str):
        super().__init__(f"Host {slot}: {reason}")
        self.slot = slot


class Peer:
    """Drain a worker's events and logs independently of every other process."""

    def __init__(self, slot: int, connection: Connection, events: Queue, log: logging.Logger, *, stage: bool):
        self.slot = slot
        self.events = events
        self.waiting = False
        self.active = monotonic()
        self.process = connection.fleet_process(stage=stage)
        self.errors = Thread(target=_logs, args=(self.process.stderr, log), daemon=True)
        self.errors.start()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()

    def send(self, kind: str, **fields) -> None:
        """Do not count time waiting at a barrier against a healthy trainer."""
        if kind in {"go", "reduce", "mean"}:
            self.waiting = False
            self.active = monotonic()
        try:
            send(self.process.stdin, kind, **fields)
        except BrokenPipeError:
            self._check_exit()
            raise

    def _check_exit(self) -> None:
        """Only a transport failure, not malformed data or a failed trainer, permits replacement."""
        code = self.process.wait(timeout=15)
        self.errors.join(timeout=2)
        if code == 255 or code < 0:
            raise LostHost(self.slot, f"lost SSH (exit {code})")
        if code:
            raise RuntimeError(f"Host {self.slot} worker exited {code}; see training.log")

    def _read(self) -> None:
        pipe = self.process.stdout
        try:
            while line := pipe.readline(65536):
                if not line.endswith("\n"):
                    if len(line) < 65536:
                        self._check_exit()
                    raise ValueError("Truncated or oversized fleet event")
                message = json.loads(line)
                self.active = monotonic()
                self.events.put((self, message))
            self._check_exit()
            self.events.put((self, {"kind": "eof"}))
        except Exception as error:
            self.events.put((self, error))

    def close(self) -> None:
        """Closing SSH also signals EOF to the remote controller listener."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=15)
        self.reader.join(timeout=2)
        self.errors.join(timeout=2)
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        self.process.stdout.close()
        self.process.stderr.close()


class FleetChannels:
    """Keep one verified shard stream per host alive across trainer restarts."""

    def __init__(self, log: logging.Logger):
        self.log = log
        self.events = Queue(maxsize=128)
        self.stagers: dict[int, Peer] = {}
        self.ready: set[int] = set()
        self.complete: set[int] = set()

    def stage(self, slot: int, connection: Connection, manifest: str, downloads: dict) -> None:
        """Start one shared downloader, never one per device."""
        peer = self.stagers[slot] = Peer(slot, connection, self.events, self.log, stage=True)
        peer.send("start", manifest=manifest, downloads=downloads)

    def remove(self, slot: int) -> None:
        self.ready.discard(slot)
        self.complete.discard(slot)
        if peer := self.stagers.pop(slot, None):
            peer.close()

    def close(self) -> None:
        for slot in list(self.stagers):
            self.remove(slot)

    def _stage_event(self, peer: Peer, message: dict) -> None:
        slot, kind = peer.slot, message["kind"]
        if kind == "stage":
            group = "training shards" if message.get("training") else "startup files"
            self.log.info("Host %d verified %d/%d %s", slot, message["done"], message["total"], group)
        elif kind == "ready" and slot not in self.ready:
            self.ready.add(slot)
            self.log.info("Host %d has all eight sources ready", slot)
        elif kind == "complete" and slot in self.ready:
            self.complete.add(slot)
        elif kind != "eof" or slot not in self.complete:
            raise RuntimeError(f"Host {slot} staging ended without a verified pack")

    def receive(self, ranks: dict[Peer, int]) -> tuple[int, dict] | None:
        """Drain events queued during setup before checking inactivity. Silence is not preemption."""
        try:
            peer, message = self.events.get(timeout=1)
        except Empty:
            now = monotonic()
            for slot, peer in self.stagers.items():
                if slot not in self.complete and now - peer.active > 600:
                    raise TimeoutError(f"Host {slot} staging stalled for ten minutes")
            for peer in ranks:
                if not peer.waiting and now - peer.active > 600:
                    raise TimeoutError(f"Host {peer.slot} replica stalled for ten minutes")
            return None
        if peer not in ranks and peer is not self.stagers.get(peer.slot):
            return None
        if isinstance(message, Exception):
            raise message
        if peer in ranks:
            return ranks[peer], message
        self._stage_event(peer, message)
        return None

    def launch(self, stack: ExitStack, hosts: list[tuple[Connection, int]], stop: Event) -> list[Peer]:
        """Assign a stable rank to each visible GPU in host order, not startup order."""
        while len(self.ready) < len(hosts) and not stop.is_set():
            self.receive({})
        if stop.is_set():
            return []
        return [stack.enter_context(closing(Peer(slot, connection, self.events, self.log, stage=False)))
                for slot, (connection, count) in enumerate(hosts) for _ in range(count)]
