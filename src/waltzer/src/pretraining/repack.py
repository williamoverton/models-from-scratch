"""Re-encode all eight frozen streams without downloading or re-splitting documents."""

import argparse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import ctypes as ct
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from model_tokenizer import Tokenizer
from model_tokenizer.pretokenization import LEADING_SPACE
import numpy as np

from .config import PACK_CONTEXT
from .pretrain_citations import WIKIPEDIA_CLEANUP, cleaned_wikipedia
from .pretrain_data import _WindowWriter
from .train_tokenizer import SOURCES, TOKENIZER, original_pack


class Converter:
    """Compile the CPU hot path once and share its immutable tables across threads."""

    def __init__(self, old: Tokenizer, new: Tokenizer):
        if new.pretokenization != LEADING_SPACE or new.vocab_size != 32768:
            raise ValueError("Expected the 32K leading-space tokenizer.")
        with TemporaryDirectory() as build:
            output = Path(build) / "repack.so"
            subprocess.run(["g++", "-std=c++20", "-O3", "-fPIC", "-shared",
                            str(Path(__file__).with_suffix(".cpp")), "-o", str(output)], check=True)
            self.lib = ct.CDLL(str(output))
        pieces = [old.vocabulary[i] for i in range(len(old.vocabulary))]
        offsets = np.cumsum([0, *map(len, pieces)], dtype=np.uint32)
        pairs = np.asarray([pair for pair, _ in new.merges], dtype=np.uint16)
        # Use Python's own Unicode version, including numeric letters and non-ASCII whitespace.
        kinds = bytes(0 if c.isnumeric() else 1 if c.isalnum() else 2 if c.isspace() else 3
                      for c in map(chr, range(0x110000)))
        self.lib.configure.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                                       ct.c_char_p, ct.c_uint16, ct.c_uint16]
        self.lib.configure.restype = None
        self.lib.configure(b"".join(pieces), offsets.ctypes.data, len(pieces), pairs.ctypes.data, len(pairs),
                           kinds, old.control_token_ids["<END_OF_DOCUMENT>"], new.control_token_ids["<END_OF_DOCUMENT>"])
        self.lib.convert.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_bool, ct.POINTER(ct.c_void_p)]
        self.lib.convert.restype = ct.c_int64

    def __call__(self, ids: np.ndarray, *, clean: bool = False) -> bytes:
        """Copy output before reusing this worker's native scratch space."""
        result = ct.c_void_p()
        count = self.lib.convert(ids.ctypes.data, ids.size, clean, ct.byref(result))
        if count < 0:
            raise ValueError("Cannot re-encode source stream.")
        return ct.string_at(result, count * 2)


def segments(root: Path, entries: list[dict], eod: int | None) -> Iterator[np.ndarray]:
    """Remove repeated boundary IDs. Cut at document boundaries only when re-encoding."""
    tail = np.empty(0, dtype="<u2")
    boundary = None
    for entry in entries:
        path = root / entry["file"]
        rows = np.memmap(path, mode="r", dtype="<u2").reshape(entry["rows"], 1025)
        if sha256(rows).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum failed: {path}")
        if (boundary is not None and boundary != rows[0, 0]) or np.any(rows[:-1, -1] != rows[1:, 0]):
            raise ValueError(f"Broken row overlap: {path}")
        boundary = rows[-1, -1]
        for start in range(0, len(rows), 1024):
            block = rows[start:start + 1024, :-1].flatten()
            if eod is None:
                yield block
                continue
            ends = np.flatnonzero(block == eod)
            if not len(ends):
                tail = np.concatenate((tail, block))
                continue
            cut = ends[-1] + 1
            yield np.concatenate((tail, block[:cut])) if tail.size else block[:cut]
            tail = block[cut:].copy()
    yield np.append(tail, boundary)


def repack(root: Path, destination: Path, converter: Converter, pool: ThreadPoolExecutor,
           workers: int, tokenizer: bytes, eod: int, old_hash: str) -> None:
    """Publish a complete replacement pack atomically; never modify a source pack."""
    manifest_bytes = (root / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    token_hash = sha256(tokenizer).hexdigest()
    source_hash = sha256(manifest_bytes).hexdigest()
    if (manifest['tokenizer_sha256'] != old_hash or manifest['context_length'] != 1024
            or sha256((root / 'tokenizer.json').read_bytes()).hexdigest() != old_hash):
        raise ValueError(f"Unexpected input pack: {root}")
    sources = manifest['sources']
    clean_train = 'wikipedia' in sources and not cleaned_wikipedia(sources['wikipedia'])
    if destination.exists():
        prior = json.loads((destination / 'manifest.json').read_bytes())
        if 'wikipedia' in sources and prior.get('sources', {}).get('wikipedia', {}).get('train_cleanup') != WIKIPEDIA_CLEANUP:
            raise FileExistsError(
                f"{destination} has missing or incompatible Wikipedia training cleanup; use a clean --output-root."
            )
        if (prior.get('repacked_from') != source_hash or prior['tokenizer_sha256'] != token_hash
                or prior['context_length'] != PACK_CONTEXT):
            raise FileExistsError(destination)
        print(f"Already packed: {destination}", flush=True)
        return
    with TemporaryDirectory(dir=destination.parent, prefix=f'.{destination.name}-') as tmp:
        staging = Path(tmp) / 'pack'
        staging.mkdir()
        (staging / 'tokenizer.json').write_bytes(tokenizer)
        for source, splits in sources.items():
            for split in ('validation', 'train'):
                clean = source == 'wikipedia' and split == 'train' and clean_train
                print(f'Packing {source} {split} at {PACK_CONTEXT:,} positions per row.', flush=True)
                if old_hash == token_hash and not clean:
                    # Preserve the exact token stream when only the physical row width changes.
                    encoded_blocks = map(np.ndarray.tobytes, segments(root, splits[split], None))
                else:
                    blocks = segments(root, splits[split], manifest['end_of_document_id'])
                    encoded_blocks = pool.map(partial(converter, clean=clean), blocks, buffersize=workers * 3)
                with closing(_WindowWriter(staging, f'{source}-{split}', PACK_CONTEXT + 1, None)) as writer:
                    for encoded in encoded_blocks:
                        writer.append(encoded)
                if not writer.total:
                    raise ValueError(f'Empty split: {source} {split}')
                splits[split] = writer.shards
                print(f'{source} {split}: {writer.total:,} windows', flush=True)
        if 'wikipedia' in sources:
            sources['wikipedia']['train_cleanup'] = WIKIPEDIA_CLEANUP
        manifest.update(context_length=PACK_CONTEXT, tokenizer_sha256=token_hash, end_of_document_id=eod,
                        repacked_from=source_hash, window_limits={'train': None, 'validation': None})
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        staging.rename(destination)


def main() -> None:
    """Retain exact source order, including the original held-out streams."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, help="Parent directory for packs (default: beside input packs)")
    parser.add_argument("--from-32k", action="store_true",
                        help="Widen the existing 32K vocabulary, 1,024-position packs without re-encoding unchanged text")
    args = parser.parse_args()
    roots = list(dict.fromkeys(map(original_pack, SOURCES)))
    if args.from_32k:
        roots = [root.with_name(root.name.replace('-8k-', '-32k-')) for root in roots]
    path = roots[0] / 'tokenizer.json'
    old = Tokenizer.load(path)
    old_hash = sha256(path.read_bytes()).hexdigest()
    new = Tokenizer.load(TOKENIZER)
    tokenizer = TOKENIZER.read_bytes()
    if args.from_32k and old_hash != sha256(tokenizer).hexdigest():
        raise ValueError("The existing 32K packs must use the selected tokenizer.")
    converter = Converter(old, new)
    if args.output_root is not None:
        args.output_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, (os.process_cpu_count() or 1) - 2)
    with ThreadPoolExecutor(workers) as pool:
        for root in roots:
            name = root.name.split('-ctx')[0].replace('-8k', '-32k') + f'-ctx{PACK_CONTEXT}'
            destination = (args.output_root or root.parent) / name
            repack(root, destination, converter, pool, workers, tokenizer,
                   new.control_token_ids['<END_OF_DOCUMENT>'], old_hash)


if __name__ == '__main__':
    main()
