"""Score LAMBADA endings with the original, local and order-shuffled history."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import batched
from pathlib import Path
import random

from model_tokenizer import Tokenizer
import numpy as np
import torch
from torch.nn import functional as F

from shared.precision import autocast

from .draft import build_model
from .train_tokenizer import TOKENIZER, TOKENIZER_64K
from .trial import ROOT, checkpoint_config


_SHA256 = {
    'development': 'f5b0f1e38fcdad6a1cd3a17bee4b6932a28cd9c5f463ada970c61de0f8679f2f',
    'test': '4ab6062b68422bf2e83653d367c9765d42404f7ec21b8b59b6518b45606aaef2',
}
_CONDITIONS = ('full', 'local', 'shuffled')


def _examples(tokenizer, context_length, final):
    """Shuffle fields in file order before grouping by answer length for batching."""
    split = 'test' if final else 'development'
    data = (ROOT / 'lambada' / f'lambada_{split}_plain_text.txt').read_bytes()
    digest = sha256(data).hexdigest()
    if digest != _SHA256[split]:
        raise ValueError(f'Wrong LAMBADA {split} corpus.')
    lines = data.decode().splitlines()
    bucket = np.empty(len(lines), dtype=np.uint8)
    pieces = np.empty(len(lines), dtype=np.int32)
    groups = defaultdict(list)
    rng = random.Random(6107)
    for row, line in enumerate(lines):
        *history, word = line.split()
        local = history[-12:]
        bucket[row] = 2 if word in local else int(word in history)
        middle = history[1:-12]
        rng.shuffle(middle)
        shuffled = [history[0], *middle, *local]
        suffix = ' ' + word
        answer = tokenizer.encode(suffix)
        pieces[row] = len(answer)
        for column, fields in enumerate((history, local, shuffled)):
            prefix = ' '.join(fields)
            left = tokenizer.encode(prefix)
            tokens = tokenizer.encode(prefix + suffix)
            if not left or not answer or tokens != left + answer:
                raise ValueError(f'Unstable answer boundary on line {row + 1}')
            if len(tokens) - 1 > context_length:
                raise ValueError(f'Input exceeds context length on line {row + 1}')
            groups[len(answer)].append((row, column, tokens))
    return groups, dict(bucket=bucket, pieces=pieces, sha256=digest)


def _score(model, sequences, count):
    """Predict each gold piece from the preceding position, never from right padding."""
    width = max(map(len, sequences))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in sequences], device='cuda')
    rows = torch.arange(len(sequences), device='cuda').repeat_interleave(count)
    steps = torch.tensor([pos for s in sequences for pos in range(len(s) - count - 1, len(s) - 1)], device='cuda')
    inputs = ids[:, :-1]
    logits = model.scores(inputs, model.hidden(inputs), (rows, steps))
    gold = ids[rows, steps + 1]
    losses = F.cross_entropy(logits.float(), gold, reduction='none')
    # A hit covers the known answer length; it does not predict a word boundary.
    matches = logits.argmax(-1) == gold
    return losses.view(-1, count).sum(1), matches.view(-1, count).all(1)


@torch.inference_mode()
def evaluate(model, groups, size):
    """Minimize padding within each group and restore corpus order on writeback."""
    nll = np.empty((size, len(_CONDITIONS)), dtype=np.float32)
    hit = np.empty_like(nll, dtype=bool)
    with autocast():
        for count, examples in groups.items():
            examples.sort(key=lambda case: len(case[2]))
            for batch in batched(examples, 32):
                rows, columns, sequences = zip(*batch, strict=True)
                losses, matches = _score(model, sequences, count)
                nll[rows, columns] = losses.cpu().numpy()
                hit[rows, columns] = matches.cpu().numpy()
    if not np.isfinite(nll).all():
        raise FloatingPointError('Non-finite LAMBADA losses')
    return nll, hit


def main() -> None:
    """Evaluate a frozen snapshot; reserve test passages for explicit final runs."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    split = 'final' if args.final else 'periodic'
    output = args.checkpoint.parent / f'narrative-{split}-{step}.npz'
    if output.exists():
        raise FileExistsError(output)
    path = {32768: TOKENIZER, 65536: TOKENIZER_64K}[meta['vocab_size']]
    if sha256(path.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer for this checkpoint.')
    config = checkpoint_config(meta['settings'])
    groups, info = _examples(Tokenizer.load(path), config.context_length, args.final)
    model = build_model(meta['vocab_size'], config, pass_conditioning=meta.get('pass_conditioning', False)).cuda().eval()
    model.load_state_dict(saved['model'])
    nll, hit = evaluate(model, groups, len(info['pieces']))
    with output.open('xb') as stream:
        np.savez(stream, nll=nll, hit=hit, **info)
    print(output, len(nll), 'endings')
    for column, name in enumerate(_CONDITIONS):
        print(name, f'{nll[:, column].mean():.3f} nats, {hit[:, column].mean():.2%} greedy hits')


if __name__ == '__main__':
    main()
