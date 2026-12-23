"""Run a fixed set of DiLoCo replicas on one or more explicitly bounded Vast contracts."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from hashlib import file_digest
import logging
from pathlib import Path
from threading import Event

from model_training.logs import SegmentLogHandler
from shared._checkpoint_io import lock_run
from shared.config import ModelConfig
from shared.model import LanguageModel
import torch

from . import lease
from .controller import _connect, _stop_requests
from .fleet_channels import FleetChannels, LostHost
from .fleet_session import follow
from .protocol import DEFAULT_BATCH, DEFAULT_CONTEXT, recipe
from .storage import Bucket, RunStore
from .transport import Connection, Interrupted, prepare_bundle
from .vast import Offer, RentalPolicy, VastPool, offers


class FleetBudget:
    """Reserve setup once per machine, but charge every replica for merges and recovery."""

    def __init__(self, policy: RentalPolicy, minutes: int, dollars: float, pack_bytes: int,
                 numel: int, hosts: int, replicas: int):
        # Replacements use the original clock and only a vacated host slot.
        self.left = dollars - hosts * policy.max_hourly * (minutes + 2) / 60
        self.setup = (pack_bytes / 1e9 + 20) * policy.max_download + 2 * policy.max_upload
        self.restore = (replicas + 1) * 1.1 * policy.max_download
        self.save = (replicas + 1) * 1.1 * policy.max_upload
        # Each change goes to R2 once and to every other machine once, not to every GPU.
        traffic = policy.max_upload + (hosts - 1) * policy.max_download if hosts > 1 else 0
        self.exchange = replicas * (numel * 2 / 1e9 * traffic + 0.01 * (policy.max_upload + policy.max_download))
        self.reserve_start(hosts)

    def reserve_start(self, hosts: int) -> None:
        """Allow every rank a restore, an initial exchange and a complete final checkpoint."""
        self.left -= hosts * self.setup + self.restore + self.exchange + self.save
        if self.left < 0:
            raise ValueError(f"Fleet budget is ${-self.left:.3f} short at the supplied caps; no new rental")

    def reserve_next(self, publishing: bool) -> bool:
        """Decide before the broadcast, while this round can still be the final one."""
        cost = self.exchange + (self.save if publishing else 0)
        if self.left < cost:
            return False
        self.left -= cost
        return True


def select(candidates: list[Offer], hosts: int, ids: list[int]) -> list[Offer]:
    """One offer per physical machine. Never substitute for an explicitly requested ID."""
    if ids:
        by_id = {offer.id: offer for offer in candidates}
        if len(ids) != hosts or any(offer_id not in by_id for offer_id in ids):
            raise ValueError("Supply one eligible --offer ID per host; no fallback for missing offers")
        candidates = [by_id[offer_id] for offer_id in ids]
    selected = {}
    for offer in candidates:
        if hosts == 1 and offer.gpus == 1:
            continue
        selected.setdefault(offer.machine_id, offer)
        if len(selected) == hosts:
            return list(selected.values())
    raise ValueError("Not enough distinct eligible fleet machines for at least two GPUs")


@dataclass
class Host:
    """A fixed group of replica slots; only the physical machine may change."""

    offer: Offer
    contract: int | None = None
    connection: Connection | None = None
    installing: Future | None = None


def _provision(hosts: list[Host], pool: VastPool, tasks: ThreadPoolExecutor, directory: Path,
               archive: Path, stop: Event, log: logging.Logger) -> None:
    """Serialize billable requests and inventory checks, overlap runtime installation."""
    def arm() -> None:
        if stop.is_set() or (directory / lease.STOP).exists() or lease.owner(directory) != pool.label:
            raise InterruptedError("Fleet lease cancelled before renting")
        with (directory / lease.PENDING).open("x") as file:
            file.write("fleet")

    for slot, host in enumerate(hosts):
        if host.connection is not None:
            continue
        offer = host.offer
        log.info("Host %d: requesting %s %dx %s in %s, machine %d, $%.4f/h with disk, $%.5f/GB down, $%.5f/GB up",
                 slot, pool.policy.market, offer.gpus, offer.gpu, offer.country, offer.machine_id,
                 offer.hourly, offer.download, offer.upload)
        host.contract = pool.create(offer, arm)
        log.info("Host %d: Vast instance %d", slot, host.contract)
        try:
            host.connection = _connect(pool, host.contract, directory, stop)
        except Interrupted as error:
            raise LostHost(slot, str(error)) from error
        host.installing = tasks.submit(host.connection.install, archive, stop, log, gpus=offer.gpus)
    for slot, host in enumerate(hosts):
        try:
            host.installing.result()
        except Interrupted as error:
            raise LostHost(slot, str(error)) from error
        except (RuntimeError, ConnectionError, TimeoutError) as error:
            instance = pool.status(host.contract)
            if instance is None or instance.state in {"stopped", "exited", "offline", "destroyed"}:
                raise LostHost(slot, "interrupted during installation") from error
            raise


def _train(hosts: list[Host], pool: VastPool, store: RunStore, pack: dict, directory: Path,
           archive: Path, stop: Event, log: logging.Logger, spending: FleetBudget, replacements: int,
           numel: int, until: int | None) -> None:
    """Retain healthy machines and their shared downloads; roll all trainers back together."""
    avoid = {host.offer.machine_id for host in hosts}
    with closing(FleetChannels(log)) as channels, ThreadPoolExecutor(max_workers=len(hosts)) as tasks:
        try:
            for attempt in range(replacements + 1):
                if stop.is_set():
                    return
                try:
                    _provision(hosts, pool, tasks, directory, archive, stop, log)
                    for slot, host in enumerate(hosts):
                        if slot not in channels.stagers and not stop.is_set():
                            files = {path: {**store.bucket.get(item, 7200), "train": item["train"]}
                                     for path, item in pack.items()}
                            channels.stage(slot, host.connection, store.state["recipe"]["pack"].rsplit("/", 1)[1], files)
                    follow(channels, [(h.connection, h.offer.gpus) for h in hosts], store, directory,
                           numel, until, stop, spending.reserve_next)
                    return
                except InterruptedError:
                    if not stop.is_set():
                        raise
                    return
                except LostHost as error:
                    log.warning("%s; fleet recovery point: %d", error, store.state["step"])
                    if (stop.is_set() or attempt == replacements or (directory / lease.PENDING).exists()
                            or (until is not None and store.state["step"] >= until)):
                        raise
                    slot = error.slot
                    lost = hosts[slot]
                    channels.remove(slot)
                    pool.destroy(lost.contract)
                    spending.reserve_start(1)
                    replacement = next((o for o in offers(pool.policy) if o.machine_id not in avoid
                                        and o.gpus == lost.offer.gpus), None)
                    if replacement is None:
                        raise RuntimeError("No replacement with the same GPU count within the fleet limits") from error
                    avoid.add(replacement.machine_id)
                    hosts[slot] = Host(replacement)
        finally:
            stop.set()


def run(directory: Path, policy: RentalPolicy, *, prefix: str, minutes: int, budget: float,
        replacements: int, resume: bool, until: int | None, hosts: int, ids: list[int], interval: int,
        batch_per_gpu: int = DEFAULT_BATCH, context_length: int = DEFAULT_CONTEXT) -> None:
    """Claim one R2 pointer and one independent deadline guard for a complete fleet."""
    if not policy.fleet or hosts < 1 or interval < 1 or (until is not None and (until < 1 or until % interval)):
        raise ValueError("Choose positive --hosts and --sync-steps and a whole number of rounds for --until-step")
    if replacements and ids:
        raise ValueError("Pinned --offer IDs cannot authorize automatic replacements")
    spec = recipe(prefix, interval, global_batch=batch_per_gpu, context_length=context_length)
    directory.mkdir(parents=True, exist_ok=True)
    log = logging.Logger("waltzer-fleet", level=logging.INFO)
    log.addHandler(logging.StreamHandler())
    with lock_run(directory), closing(SegmentLogHandler(directory / "training.log")) as handler:
        bucket = Bucket()
        store = RunStore(bucket, directory.name)
        if until is not None and until <= store.state["step"]:
            raise ValueError(f"R2 already has update {store.state['step']}; no rental needed")
        pack = bucket.pack(prefix)
        size = sum(item["size"] for item in pack.values())
        selected = select(offers(policy), hosts, ids)
        replicas = sum(o.gpus for o in selected)
        extra = 35 + 4 * (max(o.gpus for o in selected) - 1)
        if policy.disk_gb * 1e9 < size + extra * 1e9:
            raise ValueError(f"Reserve the pack size plus at least {extra} GB for runtime and per-GPU checkpoints")
        # Do not accept a host-supplied allocation size or deserialize a rented GPU's weights here.
        with torch.device("meta"):
            shape = LanguageModel(32768, ModelConfig.from_mapping(spec["settings"]["model"]))
            numel = sum(p.numel() for p in shape.parameters() if p.requires_grad)
        spending = FleetBudget(policy, minutes, budget, size, numel, hosts, replicas)
        spec["diloco"] = {"interval": interval, "replicas": replicas, "lr": 0.7, "momentum": 0.9,
                          "wire": "fp16-delta"}
        archive = directory / "worker.tar.gz"
        prepare_bundle(archive)
        with archive.open("rb") as file:
            code = file_digest(file, "sha256").hexdigest()
        with lease.guard(directory, minutes) as (label, deadline), _stop_requests(directory, deadline) as stop:
            store.claim(spec, label, resume, code)
            handler.start_segment()
            log.addHandler(handler)
            log.info("%s · Waltzer v1.1 · %d machines, %d replicas · %d-step DiLoCo · %d minutes · $%.2f total cap · %s",
                     directory.name, hosts, replicas, interval, minutes, budget, label)
            store.restore_history(directory)
            pool = VastPool(policy, label, max_hosts=hosts)
            _train([Host(offer) for offer in selected], pool, store, pack, directory, archive, stop, log,
                   spending, replacements, numel, until)
            log.info("Stopped at R2 update %d; releasing all fleet contracts", store.state["step"])
        log.info("Confirmed removal of all contracts for %s", label)
