"""Compare storage precision on a frozen Waltzer snapshot.

snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_weight_budget.py "$snapshot" --score --formats fp16 int8 int4
"""

import argparse
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
from threading import Event
import zlib

import numpy as np
import torch

from pretraining import induction
from pretraining.config import PretrainConfig
from pretraining.context_quality import context_quality
from pretraining.pretrain_citations import WikipediaCitationFilter
from pretraining.pretrain_mix import SOURCES, source_updates
from pretraining.pretrain_packs import ShuffledRows, inspect_bundle
from pretraining.train_tokenizer import TOKENIZER
from shared.config import checkpoint_config
from shared.model import LanguageModel
from shared.precision import autocast


# Tied table bits, other weight bits, number sharing a single FP16 peak.
FORMATS = {
    'fp16': (16, 16, 0),
    'int8': (8, 8, 64),
    'int6': (6, 6, 64),
    'int5': (5, 5, 64),
    'int4': (4, 4, 64),
    'int4-g32': (4, 4, 32),
    'table8-rest6': (8, 6, 64),
    'table8-rest4': (8, 4, 64),
    'table4-rest8': (4, 8, 64),
}


def round_trip(values, bits, group):
    """Return packed weight buffers and the FP16 values decoded from those buffers."""
    if bits == 16:
        return (values,), values

    # Keep tensor boundaries independent. The largest magnitude is already an FP16 value.
    groups = (values.size + group - 1) // group
    blocks = np.zeros((groups, group), dtype=np.float32)
    blocks.ravel()[:values.size] = values.ravel()
    peak = np.abs(blocks).max(axis=1).astype('<f2')
    maximum = (1 << (bits - 1)) - 1
    np.divide(blocks, peak[:, None], out=blocks, where=peak[:, None] != 0)
    blocks *= maximum
    np.rint(blocks, out=blocks)
    codes = blocks.astype(np.int8)

    if bits == 8:
        packed = codes
    else:
        # Store one bit plane at a time. Offset signed codes to fit in unsigned bits.
        unsigned = (codes + maximum).astype(np.uint8)
        packed = np.stack([np.packbits((unsigned >> i) & 1) for i in range(bits)])
        recovered = np.zeros(unsigned.size, dtype=np.uint8)
        for i, plane in enumerate(packed):
            recovered |= np.unpackbits(plane) << i
        codes = recovered.view(np.int8).reshape(blocks.shape) - maximum

    np.multiply(codes, peak[:, None], out=blocks, dtype=np.float32)
    blocks /= maximum
    restored = blocks.ravel()[:values.size].reshape(values.shape).astype('<f2')
    return (packed, peak), restored


def frequent_rows(saved, tokenizer, train):
    """Find the 4,096 most frequent target IDs without seeing validation or unused rows."""
    meta = saved['metadata']
    settings = meta['settings']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    updates = source_updates(meta, step)
    if updates is None or set(updates) != set(SOURCES) or sum(updates.values()) != step:
        raise ValueError('Expected a trial snapshot with a complete eight-source training history')
    counts = torch.zeros(tokenizer.vocab_size, device='cuda', dtype=torch.long)
    citations = WikipediaCitationFilter(tokenizer)
    for index, name in enumerate(SOURCES):
        split = train[name]
        order = ShuffledRows(len(split), settings['seed'], index)
        rows = updates[name] * settings['batch_size']
        for start in range(0, rows, 1024):
            ids = order.take(start, min(1024, rows - start))
            _, targets = split.batch(ids, counts.device, citations if name == 'wikipedia' else None)
            counts += torch.bincount(targets[targets >= 0], minlength=tokenizer.vocab_size)
    return np.argsort(-counts.cpu().numpy(), kind='stable')[:4096]


def lookup4(values):
    """Fit 16 levels per matrix using signed group maxima. Return buffers and decoded FP16."""
    groups = values.reshape(-1, 64).astype(np.float32)
    peaks = groups[np.arange(len(groups)), np.abs(groups).argmax(axis=1)].astype('<f2')
    np.divide(groups, peaks[:, None], out=groups, where=peaks[:, None] != 0)

    # Errors in a normalized group contribute in proportion to its squared peak.
    bins = np.rint((groups + 1) * 2048).astype(np.int32)
    grid = np.linspace(-1, 1, 4097)
    histogram = np.zeros(len(grid))
    for start in range(0, len(groups), 8192):
        importance = np.square(peaks[start:start + 8192].astype(np.float64))
        histogram += np.bincount(bins[start:start + 8192].ravel(), weights=importance.repeat(64),
                                 minlength=len(grid))

    # Alternate nearest-level assignment and weighted means. Keep zero and the peak exact.
    levels = np.arange(-7, 9) / 8
    for _ in range(48):
        index = np.searchsorted((levels[:-1] + levels[1:]) / 2, grid)
        weight = np.bincount(index, weights=histogram, minlength=16)
        total = np.bincount(index, weights=grid * histogram, minlength=16)
        np.divide(total, weight, out=levels, where=weight > 0)
        levels[7], levels[-1] = 0, 1

    book = levels.astype('<f2')
    levels = book.astype(np.float32)
    codes = np.searchsorted((levels[:-1] + levels[1:]) / 2, grid).astype(np.uint8)[bins]
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    codes[:, ::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    return (book, peaks, packed), (peaks[:, None] * book[codes]).reshape(values.shape)


def pack(name, values, scheme, frequent):
    """Share the same compression between input embedding and next-token prediction."""
    table = name == 'embeddings.token_embedding.weight'
    if scheme in FORMATS:
        table_bits, other_bits, group = FORMATS[scheme]
        return round_trip(values, table_bits if table else other_bits, group)
    if values.ndim != 2 or values.size < 16384:
        return (values,), values
    if table and scheme == 'lookup4-hot':
        # Store the membership bits, then both sets of rows in ascending ID order.
        selected = np.zeros(len(values), dtype=bool)
        selected[frequent] = True
        bitmap = np.packbits(selected)
        mask = np.unpackbits(bitmap).astype(bool)
        restored = np.empty_like(values)
        hot, restored[mask] = round_trip(values[mask], 8, 64)
        cold, restored[~mask] = lookup4(values[~mask])
        return (bitmap, *hot, *cold), restored
    return lookup4(values)


def measure(weights, scheme, model, frequent=None):
    """Count a real gzip stream of just the weight buffers. Optionally load a CUDA copy."""
    gzip = zlib.compressobj(level=6, wbits=31)
    packed_bytes = gzip_bytes = 0
    for name, tensor in weights.items():
        buffers, reconstructed = pack(name, tensor, scheme, frequent)
        for data in buffers:
            packed_bytes += data.nbytes
            gzip_bytes += len(gzip.compress(data))
        if model is not None:
            model.get_parameter(name).copy_(torch.from_numpy(reconstructed))
    return dict(packed=packed_bytes, gzip=gzip_bytes + len(gzip.flush()))


def score(model, bundle, validation):
    """Reuse development passages and list probes, never the two held-back splits."""
    tokenizer = bundle.tokenizer
    with autocast():
        scores = context_quality(model, validation, tokenizer.control_token_ids['<END_OF_DOCUMENT>'])
    examples = list(induction._cases(tokenizer, model.embeddings.context_length, False))
    for batch in batched(sorted(examples, key=lambda pair: len(pair[0]) + len(pair[1]['target_ids'])), 16):
        induction._score(model, batch)
    scores['complete_items'] = {variant: [r['complete_items'] for _, r in examples if r['variant'] == variant]
                                for variant in induction._VARIANTS}
    return scores


@torch.inference_mode()
def main():
    """Start each comparison from the same checkpoint, not a previous quantization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--score', action='store_true', help='Measure quality on CUDA after unpacking.')
    parser.add_argument('--formats', nargs='+', choices=[*FORMATS, 'lookup4', 'lookup4-hot'],
                        default=list(FORMATS))
    args = parser.parse_args()
    saved = torch.load(args.snapshot, mmap=True, weights_only=True, map_location='cpu')
    meta = saved['metadata']
    if meta['vocab_size'] != 32768 or meta['tokenizer_sha256'] != sha256(TOKENIZER.read_bytes()).hexdigest():
        parser.error('Expected the 32K Waltzer research tokenizer.')
    config = checkpoint_config(meta['settings'])
    with torch.device('meta'):
        model = LanguageModel(meta['vocab_size'], config)
    model.load_state_dict(saved['model'], assign=True, strict=True)
    model.fuse_qkv_for_inference()
    weights = {k: p.detach().numpy().astype('<f2') for k, p in model.named_parameters()}
    if not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError('Non-finite FP16 weights')
    frequent = None
    if args.score or 'lookup4-hot' in args.formats:
        stop = Event()
        bundle = inspect_bundle(**PretrainConfig().pack_dirs(), stop_event=stop, context_length=config.context_length)
        if bundle.manifest_sha256 != meta['manifest_sha256']:
            raise ValueError('Prepared bundle differs from the training bundle')
        splits = bundle.open_training(stop, verify_shards=False)
        if 'lookup4-hot' in args.formats:
            frequent = frequent_rows(saved, bundle.tokenizer, splits.train)
    if args.score:
        model.cuda().eval()

    for name in args.formats:
        result = measure(weights, name, model if args.score else None, frequent)
        if args.score:
            result.update(score(model, bundle, splits.validation))
        print(json.dumps(dict(snapshot=str(args.snapshot), format=name, **result), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
