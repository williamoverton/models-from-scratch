"""Publish the configured local training packs to R2, without replacing any objects."""

import argparse
import json
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic

from botocore.exceptions import ClientError

from ..config import PACK_CONTEXT, PretrainConfig
from ..pretrain_packs import inspect_bundle
from .credentials import BUCKET
from .protocol import PACK_ROOT
from .storage import Bucket
from .transfer import describe


def _inventory(bucket: Bucket, prefix: str) -> dict[str, tuple[int, str]]:
    """Single-part R2 uploads have an MD5 ETag. Include all pages, even for small shards."""
    pages = bucket.client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix + "/")
    return {row["Key"]: (row["Size"], row["ETag"].strip('"')) for page in pages for row in page.get("Contents", [])}


def _files(roots: dict[str, Path], identity: str) -> tuple[dict[Path, str], dict[Path, str]]:
    """Only publish the named tokenizer and shards of the inspected manifests, never a directory tree."""
    manifests = {}
    payload = {}
    digest = sha256()
    for root in roots.values():
        path = root / "manifest.json"
        raw = path.read_bytes()
        checksum = sha256(raw)
        digest.update(checksum.digest())
        manifests[path] = checksum.hexdigest()
        manifest = json.loads(raw)
        payload[root / "tokenizer.json"] = manifest["tokenizer_sha256"]
        for parts in manifest["sources"].values():
            for split in ("train", "validation"):
                for shard in parts[split]:
                    name = shard["file"]
                    if Path(name).name != name or not name.endswith(".bin"):
                        raise ValueError(f"Expected a shard basename: {name}")
                    payload[root / name] = shard["sha256"]
    if digest.hexdigest() != identity:
        raise ValueError("Pack changed after inspection")
    return payload, manifests


def main() -> None:
    """Resume by checking local SHA-256 and remote size/ETag. Commit the base manifest last."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", required=True, help="Authorize uploads to the private R2 bucket")
    parser.parse_args()
    roots = PretrainConfig().pack_dirs()
    bundle = inspect_bundle(**roots, stop_event=Event(), context_length=PACK_CONTEXT)
    if bundle.stored_context != PACK_CONTEXT:
        raise ValueError(f"Expected {PACK_CONTEXT} positions per stored row")
    prefix = f"{PACK_ROOT}/{bundle.manifest_sha256}"
    payload, manifests = _files(roots, bundle.manifest_sha256)
    bucket = Bucket()
    existing = _inventory(bucket, prefix)
    print(f"{BUCKET}/{prefix}: {len(payload)} data objects, {len(manifests)} manifests, {len(existing)} existing", flush=True)

    def publish(path: Path, digest: str) -> tuple[str, tuple[int, str]]:
        """R2 verifies Content-MD5 in flight. Reject even a same-length stale object."""
        item = describe(path)
        if item["sha256"] != digest:
            raise ValueError(f"Local SHA-256 mismatch: {path}")
        key = f"{prefix}/{path.parent.name}/{path.name}"
        expected = item["size"], b64decode(item["md5"]).hex()
        actual = existing.get(key)
        if actual is None:
            try:
                with path.open("rb") as data:
                    result = bucket.client.put_object(Bucket=BUCKET, Key=key, Body=data, ContentLength=item["size"],
                                                      ContentMD5=item["md5"], IfNoneMatch="*")
                actual = item["size"], result["ETag"].strip('"')
            except ClientError as error:
                # A retry after a lost acknowledgment can encounter our successful first PUT.
                if error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                    raise
                result = bucket.client.head_object(Bucket=BUCKET, Key=key)
                actual = result["ContentLength"], result["ETag"].strip('"')
        if actual != expected:
            raise ValueError(f"R2 size or checksum mismatch: {key}")
        return key, expected

    started = monotonic()
    verified = {}
    sent = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        uploads = pool.map(publish, payload.keys(), payload.values(), buffersize=24)
        for index, (key, item) in enumerate(uploads, 1):
            verified[key] = item
            if key not in existing:
                sent += item[0]
            if index == 1 or index % 250 == 0 or index == len(payload):
                print(f"Verified {index}/{len(payload)} payloads, uploaded {sent / 1e9:.2f} GB "
                      f"at {sent / (monotonic() - started) / 1e6:.2f} MB/s", flush=True)
    # Until all seven manifests exist, the controller cannot accept the pack for a rental.
    for path, digest in reversed(manifests.items()):
        key, item = publish(path, digest)
        verified[key] = item
    if _inventory(bucket, prefix) != verified:
        raise ValueError("R2 inventory disagrees with the locally verified pack")
    files = bucket.pack(prefix)
    size = sum(item["size"] for item in files.values())
    print(f"Published and verified {len(files):,} objects ({size:,} bytes): {prefix}", flush=True)


if __name__ == "__main__":
    main()
