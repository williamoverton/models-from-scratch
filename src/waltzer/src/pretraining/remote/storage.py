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

from ..pretrain_checkpoint import BEST, LATEST
from .credentials import BUCKET, load
from .protocol import HISTORY, ROOTS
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
        if not re.fullmatch(r"packs/32k-ctx1024/[0-9a-f]{64}", prefix):
            raise ValueError("Expected the content-addressed 32K, 1024-position R2 pack path")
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
                if manifest["context_length"] != 1024 or manifest["tokenizer_sha256"] != tokenizer:
                    raise ValueError(f"Incompatible R2 pack: {root}")
                expected = {"manifest.json": (len(raw), sha256(raw).hexdigest(), False),
                            "tokenizer.json": (sizes[f"{prefix}/{root}/tokenizer.json"], tokenizer, False)}
                for splits in manifest["sources"].values():
                    for split in ("train", "validation"):
                        for shard in splits[split]:
                            name = shard["file"]
                            if not re.fullmatch(r"[a-z0-9_-]+\.bin", name) or name in expected:
                                raise ValueError(f"Unsafe or duplicate shard name in {root}")
                            expected[name] = (shard["rows"] * 1025 * 2, shard["sha256"], split == "train")
                for name, (size, digest, train) in expected.items():
                    key = f"{prefix}/{root}/{name}"
                    if size <= 0 or sizes.get(key) != size:
                        raise ValueError(f"Missing or wrong-sized R2 object: {key}")
                    files[f"data/{root}/{name}"] = {"key": key, "size": size, "sha256": digest, "train": train}
        if identity.hexdigest() != prefix.rsplit("/", 1)[1]:
            raise ValueError("Pack ID differs from the ordered manifest hashes")
        return files


def _backup(source: Path, destination: Path) -> None:
    """SQLite's online backup also refreshes the database seen by an attached observer."""
    with (closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as src,
          closing(sqlite3.connect(destination)) as dest):
        src.backup(dest)


class RunStore:
    """The controller owns the run pointer. Uploaded files alone never advance it."""

    def __init__(self, bucket: Bucket, name: str):
        self.bucket = bucket
        self.prefix = f"runs/{name}/"
        self.pointer = self.prefix + "current.json"
        try:
            data, self.etag = bucket.read(self.pointer)
        except bucket.client.exceptions.NoSuchKey:
            self.etag = None
            self.state = {"step": 0, "files": {}, "owner": None}
        else:
            self.state = json.loads(data)
            files = self.state["files"]
            if files.keys() - {LATEST, BEST, HISTORY} or (self.state["step"] and not {LATEST, HISTORY} <= files.keys()):
                raise ValueError("Incomplete checkpoint manifest")
            for filename, item in files.items():
                pattern = re.escape(self.prefix) + r"[0-9a-f]{32}/" + re.escape(filename)
                if not re.fullmatch(pattern, item["key"]):
                    raise ValueError("Checkpoint reference outside this run")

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

    def prune(self) -> None:
        """After the GPU is gone, discard only unreferenced artifacts in this owned run."""
        if not self.state["owner"]:
            raise RuntimeError("An exclusive run lease is required for cleanup")
        keep = {item["key"] for item in self.state["files"].values()}
        pages = self.bucket.client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=self.prefix)
        for page in pages:
            for row in page.get("Contents", []):
                key = row["Key"]
                generation, _, name = key.removeprefix(self.prefix).partition("/")
                if key not in keep and re.fullmatch(r"[0-9a-f]{32}", generation) and name in (LATEST, BEST, HISTORY):
                    self._discard(key)

    def restore_history(self, directory: Path) -> None:
        """Restore precisely the database published with the current optimizer state."""
        if self.state["step"]:
            with TemporaryDirectory(dir=directory) as temp:
                path = Path(temp) / HISTORY
                download(path, self.bucket.get(self.state["files"][HISTORY]))
                _backup(path, directory / HISTORY)

    def downloads(self, pack: dict) -> dict:
        """Distinguish background training shards from required startup files."""
        result = {path: {**self.bucket.get(item, 7200), "train": item["train"]} for path, item in pack.items()}
        for name, item in self.state["files"].items():
            if name != HISTORY:
                result[f"run/{name}"] = self.bucket.get(item, 7200)
        return result

    def begin(self, step: int, descriptions: dict) -> tuple[dict, dict]:
        """Authorize the latest snapshot and only a changed best, never caller-selected keys."""
        if step < self.state["step"] or not step or set(descriptions) not in ({LATEST}, {LATEST, BEST}):
            raise ValueError("Unexpected checkpoint request")
        generation = self.prefix + uuid4().hex + "/"
        files = dict(self.state["files"])
        puts = {}
        for name, data in descriptions.items():
            if not (type(data["size"]) is int and 0 < data["size"] <= 1_000_000_000
                    and re.fullmatch("[0-9a-f]{64}", data["sha256"])
                    and len(b64decode(data["md5"], validate=True)) == 16):
                raise ValueError("Invalid checkpoint description")
            files[name] = {"key": generation + name, "size": data["size"], "sha256": data["sha256"],
                           "md5": data["md5"]}
            puts[name] = self.bucket.put(files[name])
        return files, puts

    def commit(self, step: int, files: dict, history: Path) -> None:
        """Verify the uploaded objects, save consistent metrics, then atomically move current."""
        client = self.bucket.client
        old = self.state["files"]
        for name, item in files.items():
            if item == old.get(name):
                continue
            head = client.head_object(Bucket=BUCKET, Key=item["key"])
            if (head["ContentLength"] != item["size"] or head["ETag"].strip('"') != b64decode(item["md5"]).hex()):
                raise ValueError(f"R2 upload integrity failure: {name}")
        with TemporaryDirectory(dir=history.parent) as temp:
            snapshot = Path(temp) / HISTORY
            _backup(history, snapshot)
            key = files[LATEST]["key"].removesuffix(LATEST) + HISTORY
            files[HISTORY] = {"key": key, **describe(snapshot)}
            with snapshot.open("rb") as file:
                client.put_object(Bucket=BUCKET, Key=key, Body=file, ContentMD5=files[HISTORY]["md5"], IfNoneMatch="*")
        self._replace(step=step, files=files)
        # A failed upload cannot touch the last committed generation. A reused best stays live.
        for name, item in old.items():
            if files[name] != item:
                self._discard(item["key"])
