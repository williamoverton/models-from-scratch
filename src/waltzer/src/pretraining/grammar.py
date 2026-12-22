"""Confirm frozen base models on original BLiMP pairs, not the BabyLM benchmark."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
from zipfile import ZipFile

from model_tokenizer import Tokenizer
import numpy as np
import torch
from torch.nn import functional as F

from shared.precision import autocast

from .draft import build_model
from .train_tokenizer import TOKENIZER
from .trial import ROOT, checkpoint_config


_SHA256 = '172a1a714d72e72a89e8384dd531483f3d0f8a9aee3d33dccaf7992d8cecbb73'


def _examples(tokenizer, context_length):
    """Group by exact token count so neither sentence needs padding."""
    path = ROOT / 'BLiMP.zip'
    if sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise ValueError('Wrong BLiMP archive.')
    eod = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    groups = defaultdict(list)
    paradigm, row, phenomenon = [], [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith('data/') or not name.endswith('.jsonl'):
                continue
            with archive.open(name) as stream:
                for pair in map(json.loads, stream):
                    index = len(row)
                    paradigm.append(pair['UID'])
                    row.append(int(pair['pairID']))
                    phenomenon.append(pair['linguistics_term'])
                    for column, key in enumerate(('sentence_good', 'sentence_bad')):
                        tokens = tokenizer.encode(pair[key])
                        if not 0 < len(tokens) <= context_length:
                            raise ValueError(f'Invalid sentence length in {name}, pair {row[-1]}')
                        groups[len(tokens)].append((index, column, [eod, *tokens]))
    return groups, dict(paradigm=paradigm, row=row, phenomenon=phenomenon, sha256=_SHA256)


@torch.inference_mode()
def evaluate(model, groups, size):
    """Sum next-token losses starting at EOD and restore good/bad corpus order."""
    nll = np.empty((size, 2), dtype=np.float32)
    lengths = np.empty_like(nll, dtype=np.int32)
    with autocast():
        for length, examples in groups.items():
            for batch in batched(examples, 1280 // length):
                rows, columns, sequences = zip(*batch, strict=True)
                ids = torch.tensor(sequences, device='cuda')
                logits = model(ids[:, :-1])
                losses = F.cross_entropy(logits.flatten(0, 1).float(), ids[:, 1:].flatten(), reduction='none')
                nll[rows, columns] = losses.view(-1, length).sum(1).cpu().numpy()
                lengths[rows, columns] = length
    if not np.isfinite(nll).all():
        raise FloatingPointError('Non-finite BLiMP losses')
    return nll, lengths


def main() -> None:
    """Use only after checkpoint selection."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    output = args.checkpoint.parent / f'grammar-final-{step}.npz'
    if output.exists():
        raise FileExistsError(output)
    if meta['vocab_size'] != 32768 or sha256(TOKENIZER.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Expected the matched 32K tokenizer.')
    config = checkpoint_config(meta['settings'])
    groups, info = _examples(Tokenizer.load(TOKENIZER), config.context_length)
    model = build_model(meta['vocab_size'], config, pass_conditioning=meta.get('pass_conditioning', False)).cuda().eval()
    model.load_state_dict(saved['model'])
    nll, lengths = evaluate(model, groups, len(info['row']))
    with output.open('xb') as stream:
        np.savez(stream, checkpoint=str(args.checkpoint), nll=nll, lengths=lengths, **info)
    hits = nll[:, 0] < nll[:, 1]
    print(output, len(hits), 'BLiMP pairs', f'{hits.mean():.2%}')
    terms = np.asarray(info['phenomenon'])
    for term in np.unique(terms):
        selected = hits[terms == term]
        print(term, len(selected), f'{selected.mean():.2%}')


if __name__ == '__main__':
    main()
