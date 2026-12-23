"""Own one paid lease, replacing only interrupted workers within the approved limits."""

from contextlib import closing, contextmanager
from hashlib import file_digest
import logging
from pathlib import Path
import signal
from threading import Event, Thread
from time import monotonic

from model_training.history import MetricsHistory
from model_training.logs import SegmentLogHandler
from shared._checkpoint_io import lock_run

from . import lease
from .protocol import DEFAULT_CONTEXT, HISTORY, recipe
from .session import follow
from .storage import Bucket, RunStore
from .transport import Connection, Interrupted, prepare_bundle
from .vast import Offer, RentalPolicy, VastPool, offers


class Spending:
    """Reserve conservatively at the caller's caps, including repeated setup and a final save."""

    def __init__(self, policy: RentalPolicy, minutes: int, dollars: float, pack_bytes: int):
        # Charge the full lease once, even if it ends early. Allow two minutes for teardown.
        self.left = dollars - policy.max_hourly * (minutes + 2) / 60
        # Allow 20 GB for OS, CUDA wheels and a restore, plus 2 GB for other outbound traffic.
        self.setup = (pack_bytes / 1e9 + 20) * policy.max_download + 2 * policy.max_upload
        self.rate = policy.max_upload

    def reserve_host(self) -> None:
        """Never request a replacement that cannot also stage the corpus and save progress."""
        if self.left < self.setup + 2 * self.rate:
            raise RuntimeError("Budget too low for lease, downloads and saves at these price caps")
        self.left -= self.setup

    def reserve_upload(self, size: int) -> bool:
        """Stop with one more full checkpoint in reserve, including protocol overhead."""
        self.left -= self.rate * (size / 1e9 + 0.05)
        if self.left < 0:
            raise RuntimeError("Checkpoint transfer exceeds the remaining budget")
        return self.left >= 2 * self.rate


@contextmanager
def _stop_requests(directory: Path, deadline: float):
    """Use a single cooperative stop event for signals, a separate CLI, or the end of a lease."""
    stop, finished = Event(), Event()
    # A 5090 host took about 150 seconds per publication. Stop can have two to drain.
    drain_seconds = min(360, (deadline - monotonic()) / 2)

    def monitor() -> None:
        """Leave room for the in-flight and final uploads without extending the lease."""
        while not finished.wait(0.5):
            if (directory / lease.STOP).exists() or monotonic() >= deadline - drain_seconds:
                stop.set()
                return

    original = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield stop
    finally:
        finished.set()
        thread.join()
        for sig, handler in original.items():
            signal.signal(sig, handler)


def _connect(pool: VastPool, contract: int, directory: Path, stop: Event) -> Connection:
    """Wait for a direct endpoint. Never train on an unverified or outbid contract."""
    deadline = monotonic() + 300
    while not stop.is_set():
        instance = pool.status(contract)
        if instance is None:
            if monotonic() >= deadline:
                raise Interrupted("New contract never appeared in Vast inventory")
            stop.wait(3)
            continue
        (directory / lease.PENDING).unlink(missing_ok=True)
        if instance.state in {"stopped", "exited", "offline", "destroyed"}:
            raise Interrupted("Instance lost before provisioning")
        if instance.host and instance.port:
            return Connection(instance.host, instance.port, directory / f"{contract}.known_hosts")
        if monotonic() >= deadline:
            raise TimeoutError("Vast did not supply a running direct SSH endpoint in five minutes")
        stop.wait(8)
    raise InterruptedError("Stopped during provisioning")


def _worker(pool: VastPool, offer: Offer, store: RunStore, directory: Path, archive: Path,
            pack: dict, until: int | None, stop: Event, spending: Spending, log: logging.Logger) -> None:
    """Own the contract from creation through confirmed deletion, including provisioning failures."""
    log.info("Requesting %s rental: %d × %s in %s, machine %d: $%.4f/h with disk, $%.5f/GB down, $%.5f/GB up",
             pool.policy.market, offer.gpus, offer.gpu, offer.country, offer.machine_id,
             offer.hourly, offer.download, offer.upload)
    def arm() -> None:
        """An ambiguous CLI timeout must not look like a successful teardown."""
        if stop.is_set() or (directory / lease.STOP).exists() or lease.owner(directory) != pool.label:
            raise InterruptedError("Lease cancelled before bidding")
        (directory / lease.PENDING).touch(exist_ok=False)

    contract = pool.create(offer, arm)
    try:
        log.info("Lease %s, Vast instance %d", pool.label, contract)
        connection = _connect(pool, contract, directory, stop)
        connection.install(archive, stop, log, gpus=offer.gpus)
        if not stop.is_set():
            follow(connection, store, directory, pack, until, stop, log, spending.reserve_upload, gpus=offer.gpus)
    except InterruptedError:
        if not stop.is_set():
            raise
    except Interrupted:
        raise
    except (RuntimeError, ConnectionError, TimeoutError) as error:
        # A training/data error with a live host must not buy another machine.
        instance = pool.status(contract)
        if instance is None or instance.state in {"stopped", "exited", "offline", "destroyed"}:
            raise Interrupted("Vast interrupted the worker") from error
        raise
    finally:
        if pool.destroy(contract):
            (directory / lease.PENDING).unlink(missing_ok=True)
        if not (directory / lease.PENDING).exists():
            log.info("Confirmed removal of Vast instance %d", contract)


def _choose(policy: RentalPolicy, avoid: set[int], pack_bytes: int, minutes: int) -> Offer:
    """Compare the rental with disk and staging fees; prefer a UK host at similar cost."""
    available = [offer for offer in offers(policy) if offer.machine_id not in avoid]
    if not available:
        raise RuntimeError(f"No eligible {policy.market} offer within the caps; no market fallback")

    def cost(offer: Offer) -> float:
        return offer.hourly * minutes / 60 + (pack_bytes / 1e9 + 20) * offer.download + 2 * offer.upload

    return min(available, key=lambda offer: cost(offer) * (1 if offer.country == "GB" else 1.05))


def run(directory: Path, policy: RentalPolicy, *, prefix: str, minutes: int, budget: float,
        replacements: int, resume: bool, until: int | None, global_batch: int | None = None,
        context_length: int = DEFAULT_CONTEXT) -> None:
    """Preflight without a rental. Each replacement uses the same archive and committed recipe."""
    if policy.fleet or policy.min_gpus != policy.max_gpus:
        raise ValueError("Single-machine training requires an exact GPU count and non-fleet policy")
    if global_batch is None:
        global_batch = policy.min_gpus
    if type(global_batch) is not int or global_batch <= 0 or global_batch % policy.min_gpus:
        raise ValueError("--global-batch must be a positive integer divisible by --gpus")
    spec = recipe(prefix, global_batch=global_batch, context_length=context_length)
    directory.mkdir(parents=True, exist_ok=True)
    log = logging.Logger("waltzer-remote", level=logging.INFO)
    log.addHandler(logging.StreamHandler())
    with lock_run(directory), closing(SegmentLogHandler(directory / "training.log")) as handler:
        bucket = Bucket()
        store = RunStore(bucket, directory.name)
        if until is not None and until <= store.state["step"]:
            raise ValueError(f"R2 already has update {store.state['step']}; no rental needed")
        pack = bucket.pack(prefix)
        size = sum(item["size"] for item in pack.values())
        if policy.disk_gb * 1e9 < size + 35e9:
            raise ValueError("Select at least 35 GB beyond the pack size for the runtime, weights and saves")
        spending = Spending(policy, minutes, budget, size)
        spending.reserve_host()
        archive = directory / "worker.tar.gz"
        prepare_bundle(archive)
        with archive.open("rb") as file:
            code = file_digest(file, "sha256").hexdigest()
        avoid = set()
        with lease.guard(directory, minutes) as (label, deadline), _stop_requests(directory, deadline) as stop:
            store.claim(spec, label, resume, code)
            handler.start_segment()
            log.addHandler(handler)
            log.info("%s · Waltzer v1.1 · GPUs: %d · global batch: %d rows · %.2f GB pack · "
                     "%d-minute lease · $%.2f planned cap · %s",
                     directory.name, policy.min_gpus, global_batch, size / 1e9, minutes, budget, label)
            pool = VastPool(policy, label)
            store.restore_history(directory)
            for attempt in range(replacements + 1):
                with closing(MetricsHistory(directory / HISTORY)) as history:
                    history.resume(store.state["step"])
                if stop.is_set():
                    break
                if attempt:
                    spending.reserve_host()
                # Vast samples each result set. Select once, immediately before renting
                # on that specific ID, then verify the actual contract against its quote.
                offer = _choose(policy, avoid, size, minutes)
                if stop.is_set():
                    break
                try:
                    _worker(pool, offer, store, directory, archive, pack, until, stop, spending, log)
                    break
                except Interrupted as error:
                    avoid.add(offer.machine_id)
                    log.warning("%s; last published update: %d", error, store.state["step"])
                    with closing(MetricsHistory(directory / HISTORY)) as history:
                        history.resume(store.state["step"])
                    if until is not None and store.state["step"] >= until:
                        break
                    if stop.is_set() or attempt == replacements or (directory / lease.PENDING).exists():
                        raise
            log.info("Stopped at R2 update %d", store.state["step"])
