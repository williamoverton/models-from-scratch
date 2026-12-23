"""Local Vast CLI boundary. Only bid contracts; never forward CLI output to logs."""

from collections.abc import Callable
import ipaddress
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SpotPolicy:
    """Explicit ceilings for one verified, direct-SSH interruptible GPU."""
    gpu: str
    bid: float
    disk_gb: int
    max_download: float
    max_upload: float
    max_hourly: float
    countries: tuple[str, ...] = tuple(
        "GB AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
    )

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", self.gpu):
            raise ValueError("Expected a Vast GPU name, e.g. RTX 5090")
        if not self.countries or not all(re.fullmatch(r"[A-Z]{2}", c) for c in self.countries):
            raise ValueError("Expected two-letter Vast country codes")
        if not _positive_int(self.disk_gb):
            raise ValueError("Vast disk size must be a positive integer in GB")
        prices = (self.bid, self.max_download, self.max_upload, self.max_hourly)
        if not all(map(_amount, prices)) or not 0 < self.bid <= self.max_hourly:
            raise ValueError("Expected finite nonnegative caps and a positive bid within the hourly cap")


@dataclass(frozen=True)
class Offer:
    """Quoted hourly bid plus disk, with separate USD per GB each way."""
    id: int
    machine_id: int
    country: str
    gpu: str
    hourly: float
    download: float
    upload: float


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


def offers(policy: SpotPolicy) -> list[Offer]:
    """Search only the interruptible market and fail closed on incomplete pricing."""
    gpu = policy.gpu.replace("_", " ")
    query = (
        "num_gpus=1 verified=true rentable=true direct_port_count>=1 cpu_arch=amd64 "
        "cuda_vers>=13.2 compute_cap>=800 gpu_ram>=16 inet_down>=300 inet_up>=50 "
        f"disk_space>={policy.disk_gb} gpu_name={gpu.replace(' ', '_')} "
        f"geolocation in [{','.join(policy.countries)}]"
    )
    rows = _rows("search", "offers", query, "--type", "bid", "--storage", str(policy.disk_gb),
                 "--order", "dph_total", "--limit", "1000")
    minimums = {"cuda_max_good": 13.2, "gpu_ram": 16000, "compute_cap": 800, "disk_space": policy.disk_gb}
    limits = {
        "min_bid": policy.bid,
        "dph_base": policy.bid,
        "dph_total": policy.max_hourly,
        "inet_down_cost": policy.max_download,
        "inet_up_cost": policy.max_upload,
    }
    result = []
    for row in rows:
        country = str(row.get("geolocation")).rsplit(",", 1)[-1].strip()
        if (country not in policy.countries or row.get("verification") != "verified"
                or row.get("rentable") is not True or row.get("cpu_arch") != "amd64"
                or row.get("gpu_name") != gpu or row.get("num_gpus") != 1
                or not _positive_int(row.get("machine_id")) or not _positive_int(row.get("direct_port_count"))):
            continue
        if any(not _amount(row.get(k)) or row[k] < v for k, v in minimums.items()):
            continue
        # Search is bid-only even when is_bid=false (no existing bid on the host).
        # --storage prices the requested allocation, not the default 5 GiB.
        if any(not _amount(row.get(k)) or row[k] > v for k, v in limits.items()):
            continue
        disk = row.get("storage_total_cost")
        if not _amount(disk) or policy.bid + disk > policy.max_hourly:
            continue
        result.append(Offer(row["id"], row["machine_id"], country, gpu, policy.bid + disk,
                            row["inet_down_cost"], row["inet_up_cost"]))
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
    """Only the controller can request a bid, and never while another one is outstanding."""
    def __init__(self, policy: SpotPolicy, label: str):
        self.policy = policy
        self.label = label
        self._uncertain = False
        self._contract: tuple[int, Offer] | None = None

    def owned(self) -> list[int]:
        return _owned(self.label)

    def destroy(self, instance_id: int) -> bool:
        """Release only this lease's instance and distinguish absence from a confirmed deletion."""
        removed = _destroy(self.label, instance_id)
        if self._contract and self._contract[0] == instance_id:
            self._contract = None
        return removed

    def create(self, offer: Offer, before_create: Callable[[], None]) -> int:
        """Bid on the chosen offer ID only; never retry an unconfirmed create."""
        if self._uncertain:
            raise RuntimeError("An earlier Vast create is unconfirmed; reconcile the lease first")
        if self._contract or self.owned():
            raise RuntimeError("Vast lease already owns an instance; refusing another rental")
        before_create()
        self._uncertain = True
        try:
            response = _vast(
                "create", "instance", str(offer.id), "--image", "ubuntu:24.04", "--ssh", "--direct",
                "--disk", str(self.policy.disk_gb), "--label", self.label, "--cancel-unavail",
                "--bid_price", str(self.policy.bid),
            )
            if (isinstance(response, dict) and response.get("success") is True
                    and _positive_int(response.get("new_contract"))):
                self._contract = response["new_contract"], offer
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
        offer = self._contract[1] if self._contract and self._contract[0] == instance_id else None
        hourly = offer.hourly if offer else policy.max_hourly
        if offer and row.get("machine_id") != offer.machine_id:
            raise RuntimeError(f"Vast instance {instance_id} does not match the selected machine")
        disk = row.get("storage_total_cost")
        if (row.get("is_bid") is not True or row.get("verification") != "verified"
                or row.get("gpu_name") != policy.gpu.replace("_", " ") or row.get("num_gpus") != 1
                or not _amount(row.get("dph_base")) or row["dph_base"] > policy.bid
                or not _amount(disk) or policy.bid + disk > hourly
                or not _amount(row.get("dph_total")) or row["dph_total"] > hourly):
            fields = ("is_bid", "verification", "gpu_name", "num_gpus", "dph_base", "storage_total_cost", "dph_total")
            quoted = {key: row.get(key) for key in fields}
            raise RuntimeError(f"Vast instance {instance_id} does not match the verified bid policy: {quoted!r}")
        # Some instance API versions only expose bandwidth rates on the offer.
        for key, cap in (
            ("inet_down_cost", offer.download if offer else policy.max_download),
            ("inet_up_cost", offer.upload if offer else policy.max_upload),
        ):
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
