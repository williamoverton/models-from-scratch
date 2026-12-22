"""Compare storage precision on a frozen Waltzer trial. See src/waltzer/README.md."""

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
from pretraining.context_quality import context_quality
from pretraining.train_tokenizer import TOKENIZER
from pretraining.trial import _paths, build_model, checkpoint_config, inspect_bundle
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


def measure(weights, layout, model):
    """Count a real gzip stream of just the weight buffers. Optionally load a CUDA copy."""
    table_bits, other_bits, group = layout
    gzip = zlib.compressobj(level=6, wbits=31)
    packed_bytes = gzip_bytes = 0
    for name, tensor in weights.items():
        bits = table_bits if name == 'embeddings.token_embedding.weight' else other_bits
        buffers, reconstructed = round_trip(tensor, bits, group)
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
    parser.add_argument('--formats', nargs='+', choices=FORMATS, default=list(FORMATS))
    args = parser.parse_args()
    saved = torch.load(args.snapshot, mmap=True, weights_only=True, map_location='cpu')
    meta = saved['metadata']
    if meta['vocab_size'] != 32768 or meta['tokenizer_sha256'] != sha256(TOKENIZER.read_bytes()).hexdigest():
        parser.error('Expected the 32K Waltzer research tokenizer.')
    config = checkpoint_config(meta['settings'])
    with torch.device('meta'):
        model = build_model(meta['vocab_size'], config, pass_conditioning=meta.get('pass_conditioning', False))
    model.load_state_dict(saved['model'], assign=True, strict=True)
    model.fuse_qkv_for_inference()
    weights = {k: p.detach().numpy().astype('<f2') for k, p in model.named_parameters()}
    if not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError('Non-finite FP16 weights')
    if args.score:
        stop = Event()
        bundle = inspect_bundle(**_paths(), stop_event=stop, context_length=config.context_length)
        if bundle.manifest_sha256 != meta['manifest_sha256']:
            raise ValueError('Validation bundle differs from the training bundle')
        validation = bundle.open_training(stop, verify_shards=False).validation
        model.cuda().eval()

    for name in args.formats:
        result = measure(weights, FORMATS[name], model if args.score else None)
        if args.score:
            result.update(score(model, bundle, validation))
        print(json.dumps(dict(snapshot=str(args.snapshot), format=name, **result), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
