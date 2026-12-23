"""Ship only the headless training runtime to a fresh Ubuntu GPU instance."""

from dataclasses import dataclass
import gzip
import hashlib
from io import BytesIO
from ipaddress import IPv4Address
import logging
import os
from pathlib import Path
import re
import subprocess
import tarfile
import threading
from time import monotonic
import tomllib


_ROOT = Path(__file__).resolve().parents[5]
# List individual modules, not globs: even a local Python file can contain secrets.
_MODULES = {
    "src/waltzer/src/pretraining": (
        "__init__ config distributed generation loop_telemetry pretrain_checkpoint pretrain_citations "
        "pretrain_mix pretrain_packs pretraining remote/__init__ remote/protocol remote/stream "
        "remote/transfer remote/worker remote/diloco remote/stage remote/replica remote/reduction"
    ),
    "src/waltzer/src/shared": (
        "__init__ _checkpoint_io config copy_attention copy_head corpus decode_residual decoding forward_trace "
        "headless model pacing precision sampling"
    ),
    "libs/model-tokenizer/src/model_tokenizer": "__init__ encoding pairs pretokenization storage tokenizer training",
    "libs/model-training/src/model_training": "__init__ history logs progress",
}

# PyPI torch's Linux wheel includes CUDA support; its toolkit extras pull in
# separately distributed NVIDIA libraries. Keep pip dependency checking enabled.
_RUNTIME = """
torch numpy pillow cuda-bindings cuda-pathfinder cuda-toolkit filelock fsspec jinja2
markupsafe mpmath networkx setuptools sympy triton typing-extensions
nvidia-cublas nvidia-cuda-cccl nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime
nvidia-cudnn-cu13 nvidia-cufft nvidia-cufile nvidia-cusolver nvidia-cusparse
nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx
""".split()
_WHEEL = re.compile(r"-(?:py2\.py3|py3|cp312)-(?:none|cp312|abi3)-(?:any|manylinux[\w.]+_x86_64)\.whl$")


class Interrupted(RuntimeError):
    """Lost lease or transport, distinct from a repeatable model or storage error."""


def _source(relative: str) -> bytes:
    """Reject symlinks anywhere along an allowlisted source path."""
    path = _ROOT / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected regular workspace file: {relative}")
    return path.read_bytes()


def _requirements() -> bytes:
    """Pin one CPython 3.12 Linux x86-64 wheel hash per runtime package."""
    packages = tomllib.loads(_source("uv.lock").decode())["package"]
    lines = []
    for name in _RUNTIME:
        package, = (item for item in packages if item["name"] == name)
        wheel, = (item for item in package["wheels"] if _WHEEL.search(item["url"]))
        lines.append(f"{name}=={package['version']} --hash={wheel['hash']}\n")
    return "".join(lines).encode()


def prepare_bundle(path: Path) -> None:
    """Build a reproducible archive without filesystem ownership, names or times."""
    with (
        path.open("wb") as output,
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as archive,
    ):
        def add(name: str, data: bytes) -> None:
            """Store only file contents and a fixed archive-relative name."""
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))

        add("requirements.txt", _requirements())
        for directory, modules in _MODULES.items():
            for module in modules.split():
                add(f"{Path(directory).name}/{module}.py", _source(f"{directory}/{module}.py"))


_INSTALL = """set -eu
umask 077
mkdir /root/waltzer
cd /root/waltzer
cat > bundle.tar.gz
echo '{digest}  bundle.tar.gz' | sha256sum --check --status
tar -xzf bundle.tar.gz
rm bundle.tar.gz
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y --no-install-recommends python3-venv ca-certificates gcc libc6-dev python3-dev
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated --disable-pip-version-check install -q --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt
.venv/bin/python - <<'PY'
import ctypes
import torch

version = ctypes.c_int()
if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) or version.value < 13020:
    raise RuntimeError("Waltzer requires a CUDA 13.2 or newer driver")
if torch.__version__ != "2.15.0+cu132" or torch.cuda.device_count() != {gpus}:
    raise RuntimeError("Runtime or visible GPU count does not match the contract")
for device in range({gpus}):
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Every GPU must support native BF16")
PY
"""


def _run(command: list[str], stdin: int, stop: threading.Event, timeout: float) -> tuple[int, str]:
    """Run a provisioning command with cancellable waits and bounded diagnostics."""
    if stop.is_set():
        raise InterruptedError("SSH provisioning stopped")
    deadline = monotonic() + timeout
    with subprocess.Popen(command, stdin=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
        try:
            assert process.stderr is not None
            os.set_blocking(process.stderr.fileno(), False)
            tail = b""
            while True:
                status = process.poll()
                data = process.stderr.read(65536)
                if data:
                    tail = (tail + data)[-4096:]
                if status is not None and not data:
                    return status, tail.decode(errors="replace").strip()
                if monotonic() >= deadline:
                    raise TimeoutError("SSH provisioning timed out")
                if stop.wait(0 if data else 0.2):
                    raise InterruptedError("SSH provisioning stopped")
        finally:
            if process.poll() is None:
                process.kill()


@dataclass(frozen=True)
class Connection:
    """Direct SSH to one public Vast instance, with a private host-key pin."""

    host: str
    port: int
    known_hosts: Path

    def __post_init__(self) -> None:
        """Never route an API-provided address into the local network."""
        address = IPv4Address(self.host)
        if not address.is_global or address.is_multicast or not 1 <= self.port <= 65535:
            raise ValueError("Expected a public IPv4 address and valid SSH port")
        if any(c in str(self.known_hosts.absolute()) for c in '\r\n"\\%$'):
            raise ValueError("Unsafe SSH known_hosts path")

    def _ssh(self, command: str, *, first_contact: bool = False) -> list[str]:
        """Trust on first contact only; require the recorded key for all payloads."""
        options = (
            "BatchMode=yes", "PreferredAuthentications=publickey", "PasswordAuthentication=no",
            "ForwardAgent=no", "ForwardX11=no", "ClearAllForwardings=yes", "UpdateHostKeys=no",
            "GlobalKnownHostsFile=/dev/null", f'UserKnownHostsFile="{self.known_hosts.absolute()}"',
            "StrictHostKeyChecking=accept-new" if first_contact else "StrictHostKeyChecking=yes",
            "ConnectTimeout=8", "ServerAliveInterval=10", "ServerAliveCountMax=3",
        )
        return [
            "ssh", "-F", "/dev/null", "-T", "-p", str(self.port),
            *(f"-o{option}" for option in options), f"root@{self.host}", command,
        ]

    def install(self, archive: Path, stop: threading.Event, log: logging.Logger, *, gpus: int = 1) -> None:
        """Wait for sshd, then upload and provision exactly once on the fresh host."""
        self.known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        log.info("Waiting for SSH at %s:%s", self.host, self.port)
        deadline = monotonic() + 120
        while True:
            status, error = _run(self._ssh("true", first_contact=True), subprocess.DEVNULL, stop, 20)
            if status == 0:
                break
            if status != 255 or monotonic() >= deadline or "Host key verification failed" in error:
                raise ConnectionError(f"SSH startup failed ({status}): {error!r}")
            if stop.wait(3):
                raise InterruptedError("SSH startup stopped")

        log.info("Installing locked CUDA runtime and Waltzer worker")
        with archive.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            source.seek(0)
            command = self._ssh(_INSTALL.format(digest=digest, gpus=gpus))
            status, error = _run(command, source.fileno(), stop, 900)
        # A preempted host can still be listed as running when OpenSSH exits.
        if (status == 255 or status < 0) and "Host key verification failed" not in error:
            raise Interrupted(f"Lost SSH during runtime installation (exit {status})")
        if status:
            raise RuntimeError(f"Worker installation failed ({status}): {error!r}")

    def fleet_process(self, *, stage: bool) -> subprocess.Popen[str]:
        """Give each stager or replica a private, full-duplex SSH channel."""
        module = "stage" if stage else "replica"
        # Keep seeded CPU initialization consistent across hosts with different SIMD support.
        command = ("cd /root/waltzer && export PYTORCH_ALLOC_CONF=expandable_segments:True "
                   f"OMP_NUM_THREADS=2 ATEN_CPU_CAPABILITY=default && exec .venv/bin/python -u -m pretraining.remote.{module}")
        return subprocess.Popen(self._ssh(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, encoding="utf-8", bufsize=1)

    def start(self) -> subprocess.Popen[str]:
        """Open the worker JSON channel; the controller drains stderr separately."""
        command = ("cd /root/waltzer && export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 "
                   "&& exec .venv/bin/python -u -m pretraining.remote.worker")
        return subprocess.Popen(
            self._ssh(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", bufsize=1,
        )
