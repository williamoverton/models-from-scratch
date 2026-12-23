"""Local Vast CLI boundary. Never switch rental markets or forward CLI output to logs."""

from collections.abc import Callable
import ipaddress
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass


_COUNTRIES = tuple(
    "GB AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
)


@dataclass(frozen=True)
class RentalPolicy:
    """Per-host limits. A bid is fixed for single leases and a ceiling for fleets."""
    gpu: str
    bid: float | None
    disk_gb: int
    max_download: float
    max_upload: float
    max_hourly: float
    countries: tuple[str, ...] = _COUNTRIES
    min_gpus: int = 1
    max_gpus: int = 1
    fleet: bool = False

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", self.gpu):
            raise ValueError("Expected a Vast GPU name, e.g. RTX 5090")
        if not self.countries or not all(re.fullmatch(r"[A-Z]{2}", c) for c in self.countries):
            raise ValueError("Expected two-letter Vast country codes")
        if not _positive_int(self.min_gpus) or not _positive_int(self.max_gpus) or self.min_gpus > self.max_gpus:
            raise ValueError("Expected positive ordered GPU count limits")
        if not self.fleet and (self.min_gpus != self.max_gpus or self.gpu.strip().lower() == "any"):
            raise ValueError("Single-machine leases require an exact GPU count and a specific GPU name")
        if self.fleet and any(c not in _COUNTRIES for c in self.countries):
            raise ValueError("Fleet hosts must be in the UK or EU")
        if not _positive_int(self.disk_gb):
            raise ValueError("Vast disk size must be a positive integer in GB")
        prices = (self.max_download, self.max_upload, self.max_hourly)
        if not all(map(_amount, prices)) or not self.max_hourly:
            raise ValueError("Expected finite nonnegative transfer caps and a positive hourly cap")
        if self.bid is not None and (not _amount(self.bid) or not 0 < self.bid <= self.max_hourly):
            raise ValueError("Expected a positive bid within the hourly cap")

    @property
    def market(self) -> str:
        """Return Vast's search type for this lease and every replacement."""
        return "on-demand" if self.bid is None else "bid"


@dataclass(frozen=True)
class Offer:
    """Quoted GPU and all-in hourly rates, with separate USD per GB each way."""
    id: int
    machine_id: int
    country: str
    gpu: str
    gpu_hourly: float
    hourly: float
    download: float
    upload: float
    gpus: int = 1
    tflops: float = 0.0


@dataclass(frozen=True)
class Instance:
    """Only information needed to wait for the worker's SSH endpoint."""
    state: str
    host: str | None
    port: int | None


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _amount(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _vast(command: str, resource: str, *args: str):
    # Separate runs and cleanup services share one account's API limits.
    # Allow CLI backoff on reads only: a timed-out create may already be billable.
    attempts = "8" if command in {"search", "show"} else "1"
    try:
        result = subprocess.run(
            ["vastai", command, resource, *args, "--raw", "--retry", attempts],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=30, check=True,
        )
        # The CLI discards the destroy response. Confirm via the inventory instead.
        if command != "destroy":
            return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        reason = "rate limited" if "too frequent" in error.doc.lower() else f"invalid JSON at {error.pos}"
        raise RuntimeError(f"Vast {command} {resource} failed ({reason}); inventory not trusted") from None
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f"Vast {command} {resource} failed ({type(exc).__name__})") from None


def _rows(*args: str) -> list[dict]:
    rows = _vast(*args)
    if not isinstance(rows, list) or not all(isinstance(r, dict) and _positive_int(r.get("id")) for r in rows):
        raise RuntimeError(f"Invalid Vast {args[1]} response")
    return rows


def _matches_price(offer: Offer, row: dict, max_hourly: float) -> bool:
    """Check both billing totals without relaxing the approved GPU bid or hourly limit."""
    base, disk, total = (row.get(key) for key in ("dph_base", "storage_total_cost", "dph_total"))
    if not all(map(_amount, (base, disk, total))):
        return False
    # Vast can round the disk fraction differently on the offer and the contract.
    limit = min(max_hourly, math.nextafter(offer.hourly, math.inf))
    return base <= offer.gpu_hourly and max(offer.gpu_hourly + disk, total) <= limit


def _matches_gpu(policy: RentalPolicy, name: str, count: int) -> bool:
    return (_positive_int(count) and policy.min_gpus <= count <= policy.max_gpus
            and isinstance(name, str) and bool(name.strip())
            and (policy.gpu.lower() == "any" or name == policy.gpu.replace("_", " ")))


def offers(policy: RentalPolicy) -> list[Offer]:
    """Search the selected market and fail closed on incomplete pricing."""
    gpu = "" if policy.gpu.lower() == "any" else f"gpu_name={policy.gpu.replace(' ', '_')} "
    count = (f"num_gpus>={policy.min_gpus} num_gpus<={policy.max_gpus}" if policy.fleet
             else f"num_gpus={policy.min_gpus}")
    query = (
        f"{count} verified=true rentable=true direct_port_count>=1 cpu_arch=amd64 "
        "cuda_vers>=13.2 compute_cap>=800 gpu_ram>=16 inet_down>=300 inet_up>=50 "
        f"disk_space>={policy.disk_gb} {gpu}"
        f"inet_down_cost<={policy.max_download} inet_up_cost<={policy.max_upload} "
        f"geolocation in [{','.join(policy.countries)}]"
    )
    rows = _rows("search", "offers", query, "--type", policy.market, "--storage", str(policy.disk_gb),
                 "--order", "dph_total", "--limit", "1000")
    minimums = {"cuda_max_good": 13.2, "gpu_ram": 16000, "compute_cap": 800, "disk_space": policy.disk_gb}
    if policy.fleet:
        minimums.update(inet_down=300, inet_up=50)
    limits = {
        "dph_base": policy.max_hourly,
        "dph_total": policy.max_hourly,
        "inet_down_cost": policy.max_download,
        "inet_up_cost": policy.max_upload,
    }
    if policy.bid is not None:
        limits.update(min_bid=policy.bid, dph_base=policy.bid)
    result = []
    for row in rows:
        country = str(row.get("geolocation")).rsplit(",", 1)[-1].strip()
        if (country not in policy.countries or row.get("verification") != "verified"
                or row.get("rentable") is not True or row.get("cpu_arch") != "amd64"
                or not _matches_gpu(policy, row.get("gpu_name"), row.get("num_gpus"))
                or not _positive_int(row.get("machine_id")) or not _positive_int(row.get("direct_port_count"))):
            continue
        if any(not _amount(row.get(k)) or row[k] < v for k, v in minimums.items()):
            continue
        if any(not _amount(row.get(k)) or row[k] > v for k, v in limits.items()):
            continue
        # A spot listing can show is_bid=false before it has a bidder. For
        # on-demand, take only a free GPU at its advertised price, not min_bid.
        if policy.bid is None and (row.get("is_bid") is not False or row.get("rented") is not False):
            continue
        disk = row.get("storage_total_cost")
        if not _amount(disk):
            continue
        gpu_hourly = row["dph_base"]
        if policy.bid is not None:
            # Vast advertises a floor, not a winning bid. Quote the increment before ranking.
            gpu_hourly = round(max(row["min_bid"], gpu_hourly) + 0.001, 6) if policy.fleet else policy.bid
            if gpu_hourly > policy.bid:
                continue
        hourly = max(row["dph_total"], gpu_hourly + disk)
        flops = row.get("total_flops")
        tflops = float(flops) if _amount(flops) else 0.0
        if hourly > policy.max_hourly or (policy.fleet and (not gpu_hourly or not tflops)):
            continue
        result.append(Offer(row["id"], row["machine_id"], country, row["gpu_name"], gpu_hourly, hourly,
                            row["inet_down_cost"], row["inet_up_cost"], row["num_gpus"], tflops))
    if policy.fleet:
        # total_flops already covers the host. Prefer GB within 1% of equal value.
        return sorted(result, key=lambda o: (-o.tflops / o.hourly * (1.01 if o.country == "GB" else 1),
                                             o.download + o.upload, o.id))
    # Prefer GB within one cent/hour, then cheaper transfers on equal rates.
    return sorted(result, key=lambda o: (o.hourly + (0 if o.country == "GB" else 0.01),
                                         o.download + o.upload, o.id))


def _inventory(label: str) -> dict[int, dict]:
    if not label.strip():
        raise ValueError("A nonempty Vast ownership label is required")
    rows = _rows("show", "instances")
    inventory = {r["id"]: r for r in rows}
    if len(inventory) != len(rows) or any("label" not in r for r in rows):
        raise RuntimeError("Cannot verify Vast ownership: duplicate ID or missing label")
    return inventory


def _owned(label: str) -> list[int]:
    return [i for i, row in _inventory(label).items() if row["label"] == label]


def _lookup(label: str, instance_id: int) -> dict | None:
    if not _positive_int(instance_id):
        raise ValueError("Invalid Vast instance ID")
    row = _inventory(label).get(instance_id)
    if row is not None and row["label"] != label:
        raise RuntimeError(f"Vast instance {instance_id} belongs to a different lease")
    return row


def _destroy(label: str, instance_id: int) -> bool:
    if _lookup(label, instance_id) is None:
        return False
    _vast("destroy", "instance", str(instance_id), "-y")
    for delay in (1, 2, 4, 8):
        time.sleep(delay)
        if instance_id not in _inventory(label):
            return True
    raise RuntimeError(f"Vast instance {instance_id} still listed after destroy; check billing")


def destroy_owned(label: str) -> int:
    """Return the number of matching rentals actually found and removed."""
    failures = []
    ids = _owned(label)
    for instance_id in ids:
        try:
            _destroy(label, instance_id)
        except RuntimeError:
            failures.append(instance_id)
    if failures:
        raise RuntimeError(f"Could not confirm Vast cleanup for IDs {failures}; check billing")
    return len(ids)


class VastPool:
    """Track each approved contract under one label. Callers serialize creates."""
    def __init__(self, policy: RentalPolicy, label: str, *, max_hosts: int = 1):
        if not _positive_int(max_hosts) or (not policy.fleet and max_hosts != 1):
            raise ValueError("Expected a positive host limit, exactly one outside fleet mode")
        self._max_hosts = max_hosts
        self.policy = policy
        self.label = label
        self._uncertain = False
        self._contracts: dict[int, Offer] = {}

    def owned(self) -> list[int]:
        return _owned(self.label)

    def destroy(self, instance_id: int) -> bool:
        """Release only this lease's instance and distinguish absence from a confirmed deletion."""
        if self.policy.fleet and instance_id not in self._contracts:
            raise RuntimeError(f"No approved quote for Vast instance {instance_id}")
        removed = _destroy(self.label, instance_id)
        # A verified absence is also a released slot. An ambiguous create is guarded separately.
        self._contracts.pop(instance_id, None)
        return removed

    def create(self, offer: Offer, before_create: Callable[[], None]) -> int:
        """Rent the chosen offer ID only; never retry an unconfirmed create."""
        if self._uncertain:
            raise RuntimeError("An earlier Vast create is unconfirmed; reconcile the lease first")
        if len(self._contracts) >= self._max_hosts:
            raise RuntimeError("Vast lease has reached its host limit")
        if any(o.machine_id == offer.machine_id or o.id == offer.id for o in self._contracts.values()):
            raise RuntimeError("Vast lease already holds this machine or offer")
        policy = self.policy
        if not _positive_int(offer.id) or not _positive_int(offer.machine_id):
            raise ValueError("Expected numeric Vast offer and machine IDs")
        if not _matches_gpu(policy, offer.gpu, offer.gpus) or offer.country not in policy.countries:
            raise ValueError("Vast GPU or country outside rental policy")
        if policy.fleet and (
            not all(map(_amount, (offer.tflops, offer.gpu_hourly, offer.hourly, offer.download, offer.upload)))
            or not offer.tflops or not 0 < offer.gpu_hourly <= offer.hourly <= policy.max_hourly
            or (policy.bid is not None and offer.gpu_hourly > policy.bid)
            or offer.download > policy.max_download or offer.upload > policy.max_upload
        ):
            raise ValueError("Vast offer outside fleet policy")
        if set(self.owned()) != self._contracts.keys():
            raise RuntimeError("Unexpected Vast lease inventory; refusing another rental")
        # Omitting --bid_price requests an on-demand contract from Vast.
        bid = offer.gpu_hourly if policy.fleet else policy.bid
        pricing = () if policy.bid is None else ("--bid_price", str(bid))
        before_create()
        self._uncertain = True
        try:
            response = _vast(
                "create", "instance", str(offer.id), "--image", "ubuntu:24.04", "--ssh", "--direct",
                "--disk", str(self.policy.disk_gb), "--label", self.label, "--cancel-unavail", *pricing,
            )
            if (isinstance(response, dict) and response.get("success") is True
                    and _positive_int(response.get("new_contract")) and response["new_contract"] not in self._contracts):
                self._contracts[response["new_contract"]] = offer
                self._uncertain = False
                return response["new_contract"]
        except RuntimeError:
            pass
        # Never issue a second create, even when the immediate listing is empty.
        raise RuntimeError(f"Unconfirmed Vast create; reconcile lease before retry. Owned IDs: {self.owned()}")

    def status(self, instance_id: int) -> Instance | None:
        row = _lookup(self.label, instance_id)
        if row is None:
            return None
        policy = self.policy
        offer = self._contracts.get(instance_id)
        if offer is None:
            raise RuntimeError(f"No approved quote for Vast instance {instance_id}")
        if not _positive_int(row.get("machine_id")) or row["machine_id"] != offer.machine_id:
            raise RuntimeError(f"Vast instance {instance_id} does not match the selected machine")
        if (row.get("is_bid") is not (policy.bid is not None) or row.get("verification") != "verified"
                or row.get("gpu_name") != offer.gpu or not _positive_int(row.get("num_gpus"))
                or row["num_gpus"] != offer.gpus or not _matches_price(offer, row, policy.max_hourly)):
            fields = ("is_bid", "verification", "gpu_name", "num_gpus", "dph_base", "storage_total_cost", "dph_total")
            quoted = {key: row.get(key) for key in fields}
            raise RuntimeError(f"Vast instance {instance_id} does not match the {policy.market} quote: {quoted!r}")
        if policy.fleet:
            country = str(row.get("geolocation")).rsplit(",", 1)[-1].strip()
            if country != offer.country or row.get("country_code", country) != offer.country:
                raise RuntimeError(f"Vast instance {instance_id} differs from the approved country")
            for field, minimum in (("cuda_max_good", 13.2), ("compute_cap", 800), ("gpu_ram", 16000)):
                if not _amount(row.get(field)) or row[field] < minimum:
                    raise RuntimeError(f"Vast instance {instance_id} requires {field} >= {minimum}")
        # Some instance API versions only expose bandwidth rates on the offer.
        for key, cap in (("inet_down_cost", offer.download), ("inet_up_cost", offer.upload)):
            if key in row and (not _amount(row[key]) or row[key] > cap):
                raise RuntimeError(f"Vast instance {instance_id} exceeds the transfer policy")
        state = row.get("actual_status", "")
        if state is None:
            state = "created"
        if not isinstance(state, str) or not re.fullmatch("[a-z_]+", state):
            raise RuntimeError("Invalid Vast instance status")
        ports = row.get("ports")
        if state != "running" or not ports or not row.get("public_ipaddr"):
            return Instance(state, None, None)
        try:
            if isinstance(ports, str):
                ports = json.loads(ports)
            if not ports.get("22/tcp"):
                return Instance(state, None, None)
            host = ipaddress.IPv4Address(row["public_ipaddr"])
            port = int(ports["22/tcp"][0]["HostPort"])
            if not host.is_global or host.is_multicast or not 1 <= port <= 65535:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            raise RuntimeError("Invalid Vast direct SSH endpoint") from None
        return Instance(state, str(host), port)
