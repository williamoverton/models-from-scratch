"""Compare vocabulary experiments on the same UTF-8 continuations, not the same token count."""

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
from threading import Event

from model_tokenizer import Tokenizer
from model_tokenizer.pretokenization import LEADING_SPACE, split_chunks
import torch
from torch.nn import functional as F

from shared.model import LanguageModel
from shared.precision import autocast

from .context_quality import _excerpts
from .pretrain_mix import SOURCES
from .pretrain_packs import inspect_bundle
from .train_tokenizer import TOKENIZER, TOKENIZER_64K
from .trial import _paths, build_model, checkpoint_config


def _continuation(reference: Tokenizer, row) -> tuple[str, str]:
    """Cut near 192 reference tokens, at a boundary neither tokenizer can merge across."""
    pieces = [reference.vocabulary[int(token)] for token in row]
    # Only the two outer edges of the sampled span may split UTF-8 characters.
    text = b''.join(pieces).decode('utf-8', errors='ignore')
    chunks = split_chunks(text, pretokenization=LEADING_SPACE)
    if len(chunks) < 2:
        raise ValueError('No shared continuation boundary in the reference passage.')
    target = sum(map(len, pieces[:192]))
    offset = 0
    for index, chunk in enumerate(chunks[:-1], 1):
        offset += len(chunk)
        if offset >= target:
            break
    return b''.join(chunks[:index]).decode(), b''.join(chunks[index:]).decode()


@torch.inference_mode()
def measure(model: LanguageModel, tokenizer: Tokenizer, reference: Tokenizer, validation) -> dict:
    """Score the periodic passages only. Aggregate by total target bytes, including spaces."""
    rows = []
    eod = reference.control_token_ids['<END_OF_DOCUMENT>']
    for index, source in enumerate(SOURCES):
        for row in _excerpts(validation[source], index, eod, final=False):
            prefix, suffix = _continuation(reference, row)
            left, right = tokenizer.encode(prefix), tokenizer.encode(suffix)
            ids = torch.tensor([left + right], device='cuda')
            with autocast():
                hidden = model.hidden(ids[:, :-1])
                logits = model.scores(ids[:, :-1], hidden, (0, slice(len(left) - 1, None)))
                loss = F.cross_entropy(logits, ids[0, len(left):], reduction='sum')
            rows.append({'source': source, 'text_sha256': sha256((prefix + suffix).encode()).hexdigest(),
                         'bytes': len(suffix.encode()), 'tokens': len(right), 'bits': loss.item() / log(2)})
    size = sum(r['bytes'] for r in rows)
    return {'bits_per_byte': sum(r['bits'] for r in rows) / size, 'bytes': size, 'passages': rows}


def main() -> None:
    """Load a frozen read-conv or factorized checkpoint and retain per-passage evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    path = parser.parse_args().checkpoint
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    meta = saved['metadata']
    step = saved['progress']['step']
    output = path.parent / f'bytes-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    vocab = {32768: TOKENIZER, 65536: TOKENIZER_64K}[meta['vocab_size']]
    if sha256(vocab.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer for this checkpoint.')
    tokenizer = Tokenizer.load(vocab)
    stop = Event()
    bundle = inspect_bundle(**_paths(), stop_event=stop, context_length=800)
    validation = bundle.open_training(stop, verify_shards=False).validation
    config = checkpoint_config(meta['settings'])
    model = build_model(meta['vocab_size'], config, pass_conditioning=meta.get('pass_conditioning', False)).cuda().eval()
    model.load_state_dict(saved['model'])
    result = measure(model, tokenizer, bundle.tokenizer, validation)
    result.update(step=step, checkpoint=str(path), tokenizer=meta['tokenizer_sha256'], reference=bundle.manifest_sha256)
    with output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)
    print(output, result['bits_per_byte'], result['bytes'])


if __name__ == '__main__':
    main()
