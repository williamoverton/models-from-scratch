"""Workstation-only R2 access. One conditional manifest PUT commits a complete training step."""

from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from botocore.session import get_session

from ..config import PACK_CONTEXT
from ..pretrain_checkpoint import BEST, LATEST
from ..pretrain_citations import cleaned_wikipedia
from .credentials import BUCKET, load
from .protocol import HISTORY, PACK_ROOT, ROOTS
from .transfer import describe, download


class Bucket:
    """Issue temporary permissions for individual objects, never for a directory or bucket."""

    def __init__(self) -> None:
        keys = load()
        self.client = get_session().create_client(
            "s3", region_name="auto", endpoint_url=f"https://{keys['account']}.r2.cloudflarestorage.com",
            aws_access_key_id=keys["key"], aws_secret_access_key=keys["secret"],
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                          request_checksum_calculation="when_required", response_checksum_validation="when_required",
                          connect_timeout=10, read_timeout=30, retries={"total_max_attempts": 3, "mode": "standard"}),
        )

    def read(self, key: str) -> tuple[bytes, str]:
        """Read a small manifest and its concurrency token in one request."""
        result = self.client.get_object(Bucket=BUCKET, Key=key)
        with closing(result["Body"]) as body:
            return body.read(), result["ETag"]

    def get(self, item: dict, seconds: int = 1800) -> dict:
        """Sign only when the consumer is ready to download."""
        url = self.client.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": item["key"]},
                                                 ExpiresIn=seconds)
        return {"url": url, "size": item["size"], "sha256": item["sha256"]}

    def put(self, item: dict) -> dict:
        """Bind size, content checksum and create-only semantics into the signature."""
        params = {"Bucket": BUCKET, "Key": item["key"], "ContentLength": item["size"],
                  "ContentMD5": item["md5"], "IfNoneMatch": "*"}
        url = self.client.generate_presigned_url("put_object", Params=params, ExpiresIn=600)
        return {"url": url, "headers": {"Content-Length": str(item["size"]), "Content-MD5": item["md5"],
                                         "If-None-Match": "*"}}

    def pack(self, prefix: str) -> dict[str, dict]:
        """Verify all seven manifests and every expected object size before renting."""
        if not re.fullmatch(rf"{PACK_ROOT}/[0-9a-f]{{64}}", prefix):
            raise ValueError(f"Expected a content-addressed R2 pack under {PACK_ROOT}/")
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix + "/")
        sizes = {row["Key"]: row["Size"] for page in pages for row in page.get("Contents", [])}
        files = {}
        identity = sha256()
        tokenizer = None
        with ThreadPoolExecutor(max_workers=len(ROOTS)) as pool:
            manifests = pool.map(self.read, [f"{prefix}/{root}/manifest.json" for root in ROOTS.values()])
            for root, (raw, _) in zip(ROOTS.values(), manifests, strict=True):
                manifest = json.loads(raw)
                identity.update(sha256(raw).digest())
                tokenizer = tokenizer or manifest["tokenizer_sha256"]
                if manifest["context_length"] != PACK_CONTEXT or manifest["tokenizer_sha256"] != tokenizer:
                    raise ValueError(f"Incompatible R2 pack: {root}")
                if root == ROOTS["data_dir"] and not cleaned_wikipedia(manifest["sources"]["wikipedia"]):
                    raise ValueError("R2 pack requires Wikipedia training cleanup before tokenization")
                expected = {"manifest.json": (len(raw), sha256(raw).hexdigest(), False),
                            "tokenizer.json": (sizes[f"{prefix}/{root}/tokenizer.json"], tokenizer, False)}
                for splits in manifest["sources"].values():
                    for split in ("train", "validation"):
                        for shard in splits[split]:
                            name = shard["file"]
                            if not re.fullmatch(r"[a-z0-9_-]+\.bin", name) or name in expected:
                                raise ValueError(f"Unsafe or duplicate shard name in {root}")
                            size = shard["rows"] * (PACK_CONTEXT + 1) * 2
                            expected[name] = (size, shard["sha256"], split == "train")
                for name, (size, digest, train) in expected.items():
                    key = f"{prefix}/{root}/{name}"
                    if size <= 0 or sizes.get(key) != size:
                        raise ValueError(f"Missing or wrong-sized R2 object: {key}")
                    files[f"data/{root}/{name}"] = {"key": key, "size": size, "sha256": digest, "train": train}
        if identity.hexdigest() != prefix.rsplit("/", 1)[1]:
            raise ValueError("Pack ID differs from the ordered manifest hashes")
        return files


def backup_history(source: Path, destination: Path) -> None:
    """SQLite's online backup also refreshes the database seen by an attached observer."""
    with (closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as src,
          closing(sqlite3.connect(destination)) as dest):
        src.backup(dest)


def replica_file(rank: int) -> str:
    """Rank zero remains the canonical checkpoint for sampling and export."""
    if type(rank) is not int or rank < 0:
        raise ValueError("Expected a nonnegative replica rank")
    return LATEST if rank == 0 else f"replica-{rank}.pt"


def _replicas(recipe: dict) -> int | None:
    if not isinstance(recipe, dict):
        raise ValueError("Invalid training recipe")
    if "diloco" not in recipe:
        return None
    settings = recipe["diloco"]
    count = settings.get("replicas") if isinstance(settings, dict) else None
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive DiLoCo replica count")
    return count


def _check_description(data: dict) -> None:
    if not (isinstance(data, dict) and type(data.get("size")) is int and 0 < data["size"] <= 1_000_000_000
            and isinstance(data.get("sha256"), str) and re.fullmatch("[0-9a-f]{64}", data["sha256"])
            and isinstance(data.get("md5"), str) and len(b64decode(data["md5"], validate=True)) == 16):
        raise ValueError("Invalid checkpoint description")


class RunStore:
    """The controller owns the run pointer. Uploaded files alone never advance it."""

    def __init__(self, bucket: Bucket, name: str):
        self.bucket = bucket
        self.prefix = f"runs/{name}/"
        self.pointer = self.prefix + "current.json"
        self._issued_deltas: set[str] = set()
        try:
            data, self.etag = bucket.read(self.pointer)
        except bucket.client.exceptions.NoSuchKey:
            self.etag = None
            self.state = {"step": 0, "files": {}, "owner": None}
        else:
            self.state = json.loads(data)
            if not isinstance(self.state, dict) or "recipe" not in self.state or "owner" not in self.state:
                raise ValueError("Invalid run manifest")
            self._validate(self.state.get("step"), self.state.get("files"))

    def _check_names(self, files: dict, *, history: bool) -> None:
        count = _replicas(self.state["recipe"]) or 1
        if (len(files) != count + history + (BEST in files) or (HISTORY in files) != history
                or any(replica_file(rank) not in files for rank in range(count))):
            raise ValueError("Incomplete checkpoint generation or unexpected filename")

    def _validate(self, step: int, files: dict) -> None:
        if type(step) is not int or step < 0 or not isinstance(files, dict):
            raise ValueError("Invalid checkpoint manifest")
        if not step:
            _replicas(self.state.get("recipe"))
            if files:
                raise ValueError("Unexpected files for a fresh run")
            return
        self._check_names(files, history=True)
        generation = None
        for name, item in files.items():
            _check_description(item)
            key = item.get("key")
            pattern = re.escape(self.prefix) + r"([0-9a-f]{32})/" + re.escape(name)
            if not isinstance(key, str) or not (match := re.fullmatch(pattern, key)):
                raise ValueError("Checkpoint reference outside this run")
            if name != BEST:
                generation = generation or match[1]
                if match[1] != generation:
                    raise ValueError("Mixed checkpoint generations")

    def _replace(self, **updates) -> None:
        """Reject stale or concurrent writers, including first-writer races."""
        state = {**self.state, **updates}
        condition = {"IfMatch": self.etag} if self.etag else {"IfNoneMatch": "*"}
        response = self.bucket.client.put_object(Bucket=BUCKET, Key=self.pointer, **condition,
                                                 Body=json.dumps(state, allow_nan=False).encode())
        self.etag = response["ETag"]
        self.state = state

    def claim(self, recipe: dict, label: str, resume: bool, code: str) -> None:
        """Claim an idle, compatible run before the first create request."""
        if self.state["owner"]:
            raise RuntimeError("Run has an outstanding lease; stop or clean up its original controller first")
        if resume != bool(self.etag):
            raise ValueError("No R2 run to resume" if resume else "Run already exists; explicitly use --resume")
        _replicas(recipe)
        if resume and self.state["recipe"] != recipe:
            raise ValueError("Refusing to change model, pack, mix or training recipe on resume")
        self._replace(owner=label, recipe=recipe, code_sha256=code)

    def release(self, label: str) -> None:
        """Only release the lease whose GPU is known to have been removed."""
        if self.state["owner"] == label:
            self._replace(owner=None)

    def _discard(self, key: str) -> None:
        """Failure to reclaim space is not a failed checkpoint; the next cleanup tries again."""
        try:
            self.bucket.client.delete_object(Bucket=BUCKET, Key=key)
        except (BotoCoreError, ClientError):
            logging.warning("Could not reclaim obsolete R2 object %s", key)

    def share_delta(self, rank: int, description: dict, numel: int) -> tuple[dict, dict]:
        """Sign a single transient FP16 replica update, independent of checkpoint generations."""
        if not self.state["owner"]:
            raise RuntimeError("An exclusive run lease is required for delta exchange")
        count = _replicas(self.state["recipe"])
        if count is None or type(rank) is not int or not 0 <= rank < count:
            raise ValueError("Rank outside this DiLoCo run")
        _check_description(description)
        if type(numel) is not int or description["size"] != 2 * numel:
            raise ValueError("Unexpected FP16 delta size")
        key = f"{self.prefix}deltas/{uuid4().hex}/{rank}.bin"
        item = {"key": key, "size": description["size"], "sha256": description["sha256"],
                "md5": description["md5"]}
        put = self.bucket.put(item)
        self._issued_deltas.add(key)
        return item, put

    def discard_delta(self, item: dict) -> None:
        """Only reclaim keys generated by this controller; prune handles interrupted exchanges."""
        if not self.state["owner"]:
            raise RuntimeError("An exclusive run lease is required for delta cleanup")
        key = item.get("key")
        if not isinstance(key, str) or key not in self._issued_deltas:
            raise ValueError("Unknown delta object")
        self._issued_deltas.remove(key)
        self._discard(key)

    def prune(self) -> None:
        """After the GPU is gone, discard only unreferenced artifacts in this owned run."""
        if not self.state["owner"]:
            raise RuntimeError("An exclusive run lease is required for cleanup")
        keep = {item["key"] for item in self.state["files"].values()}
        replicas = _replicas(self.state["recipe"])
        count = replicas or 1
        pages = self.bucket.client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=self.prefix)
        for page in pages:
            for row in page.get("Contents", []):
                key = row["Key"]
                if key in keep or not key.startswith(self.prefix):
                    continue
                generation, _, name = key.removeprefix(self.prefix).partition("/")
                if replicas and generation == "deltas":
                    delta = re.fullmatch(r"[0-9a-f]{32}/(0|[1-9][0-9]*)\.bin", name)
                    if delta and int(delta[1]) < replicas:
                        self._issued_deltas.discard(key)
                        self._discard(key)
                    continue
                if not re.fullmatch(r"[0-9a-f]{32}", generation):
                    continue
                replica = re.fullmatch(r"replica-([1-9][0-9]*)\.pt", name)
                if name in (LATEST, BEST, HISTORY) or (replica and int(replica[1]) < count):
                    self._discard(key)

    def restore_history(self, directory: Path) -> None:
        """Restore precisely the database published with the current optimizer state."""
        if self.state["step"]:
            with TemporaryDirectory(dir=directory) as temp:
                path = Path(temp) / HISTORY
                download(path, self.bucket.get(self.state["files"][HISTORY]))
                backup_history(path, directory / HISTORY)

    def downloads(self, pack: dict) -> dict:
        """Distinguish background training shards from required startup files."""
        if _replicas(self.state.get("recipe", {})) is not None:
            raise ValueError("DiLoCo requires rank-specific downloads")
        result = {path: {**self.bucket.get(item, 7200), "train": item["train"]} for path, item in pack.items()}
        for name, item in self.state["files"].items():
            if name != HISTORY:
                result[f"run/{name}"] = self.bucket.get(item, 7200)
        return result

    def replica_downloads(self, rank: int) -> dict:
        """Expose one local optimizer state under the worker's usual checkpoint name."""
        name = replica_file(rank)
        count = _replicas(self.state["recipe"])
        if count is None or rank >= count:
            raise ValueError("Rank outside this DiLoCo run")
        files = self.state["files"]
        if not files:
            return {}
        result = {LATEST: self.bucket.get(files[name], 7200)}
        if rank == 0 and BEST in files:
            result[BEST] = self.bucket.get(files[BEST], 7200)
        return result

    def begin(self, step: int, descriptions: dict) -> tuple[dict, dict]:
        """Authorize the latest snapshot and only a changed best, never caller-selected keys."""
        if not self.state["owner"]:
            raise RuntimeError("An exclusive run lease is required for publication")
        if type(step) is not int or step < self.state["step"] or not step or not isinstance(descriptions, dict):
            raise ValueError("Unexpected checkpoint request")
        self._check_names(descriptions, history=False)
        generation = self.prefix + uuid4().hex + "/"
        files = dict(self.state["files"])
        puts = {}
        for name, data in descriptions.items():
            _check_description(data)
            files[name] = {"key": generation + name, "size": data["size"], "sha256": data["sha256"],
                           "md5": data["md5"]}
            puts[name] = self.bucket.put(files[name])
        return files, puts

    def commit(self, step: int, files: dict, snapshot: Path) -> None:
        """Verify the uploaded objects, publish the frozen metrics, then atomically move current."""
        client = self.bucket.client
        old = self.state["files"]
        if not self.state["owner"]:
            raise RuntimeError("An exclusive run lease is required for publication")
        if type(step) is not int or not step or step < self.state["step"] or (BEST in old and BEST not in files):
            raise ValueError("Unexpected checkpoint commit")
        self._check_names(files, history=HISTORY in old)
        generation = files[LATEST]["key"].removesuffix(LATEST)
        if files[LATEST]["key"] == old.get(LATEST, {}).get("key"):
            raise ValueError("Checkpoint generation already published")
        if BEST in files and files[BEST] != old.get(BEST) and files[BEST]["key"] != generation + BEST:
            raise ValueError("Changed best must belong to the new generation")
        key = generation + HISTORY
        files[HISTORY] = {"key": key, **describe(snapshot)}
        self._validate(step, files)
        for name, item in files.items():
            if name == HISTORY or item == old.get(name):
                continue
            head = client.head_object(Bucket=BUCKET, Key=item["key"])
            if (head["ContentLength"] != item["size"] or head["ETag"].strip('"') != b64decode(item["md5"]).hex()):
                raise ValueError(f"R2 upload integrity failure: {name}")
        with snapshot.open("rb") as file:
            client.put_object(Bucket=BUCKET, Key=key, Body=file, ContentMD5=files[HISTORY]["md5"], IfNoneMatch="*")
        self._replace(step=step, files=files)
        # A failed upload cannot touch the last committed generation. A reused best stays live.
        for name, item in old.items():
            if files[name] != item:
                self._discard(item["key"])
