"""Can learning lists on other topics teach a frozen 32K base how to extend a category?

snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_assistant/list_transfer.py "$snapshot" related --steps 192
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from threading import Event
from time import perf_counter
from zipfile import ZipFile

import torch
from torch.nn.utils.rnn import pad_sequence

from adapt import DEVICE, SETTINGS, update
from bindings import training_copy
from pretraining.categories import _BANKS, evaluate
from pretraining.config import PROBE_DATA, PretrainConfig
from pretraining.context_quality import context_quality
from pretraining.pretrain_packs import inspect_bundle
from pretraining.train_tokenizer import TOKENIZER
from shared.precision import autocast
from tool_calling.batching import IGNORE_TARGET
from tool_calling.prepare_data import _sha256


WORDNET_SHA256 = 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'


def families(tokenizer):
    """Read direct noun parents from Princeton WordNet 3.0, not transitive descendants."""
    path = PROBE_DATA / 'wordnet.zip'
    if _sha256(path) != WORDNET_SHA256:
        raise ValueError('Expected the WordNet 3.0 archive distributed by NLTK.')
    exclude = {w.lower() for label, items in _BANKS[0].items() for w in (label + ' ' + items).split()}
    names, children = {}, defaultdict(set)
    with ZipFile(path) as archive, archive.open('wordnet/data.noun') as lines:
        for line in lines:
            if line.startswith(b' '):
                continue
            fields = line.split(b'|', 1)[0].decode().split()
            # Exclude animal, plant, body, artifact, location and activity domains.
            if int(fields[1]) not in (7, 9, 11, 12, 14, 16, 19, 21, 22, 23, 24, 25, 26, 28):
                continue
            term = fields[4].replace('_', ' ').capitalize()
            if not re.fullmatch('[A-Za-z]+(?: [a-z]+)?', term) or set(term.lower().split()) & exclude:
                continue
            if len(tokenizer.encode(' ' + term)) > 4:
                continue
            names[fields[0]] = term
            # Skip the hex-counted lemma/id pairs and pointer count. @ is a hypernym.
            for j in range(5 + 2 * int(fields[3], 16), len(fields), 4):
                if fields[j] == '@':
                    children[fields[j + 1]].add(term)
    return [(names[k], sorted(group - {names[k]})) for k, group in children.items()
            if k in names and len(group - {names[k]}) >= 7]


def lessons(groups, steps, shuffled):
    """Preserve each column's exact words within the update, even in the shuffled arm."""
    rng = Random(SETTINGS.seed)
    for _ in range(steps):
        while True:
            chosen = rng.sample(groups, 8)
            words = [rng.sample(pool, 7) for _, pool in chosen]
            if len({w for row in words for w in row}) == 56 and len({title for title, _ in chosen}) == 8:
                break
        offsets = rng.sample(range(1, 8), 7)
        batch = []
        for i, (title, _) in enumerate(chosen):
            items = [words[(i + offset) % 8 if shuffled else i][j] for j, offset in enumerate(offsets)]
            batch.append(title + ':\n' + ''.join(f'- {word}\n' for word in items))
        yield batch


def train(model, optimizer, scaler, tokenizer, batches):
    """Next-token prediction on full lists only. Never update the original checkpoint."""
    model.train()
    digest, counts, losses = sha256(), [], []
    eod = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    for step, batch in enumerate(batches, 1):
        sequences = [torch.tensor([eod, *tokenizer.encode(text), eod]) for text in batch]
        ids = pad_sequence(sequences, batch_first=True, padding_value=IGNORE_TARGET).to(DEVICE)
        inputs = ids[:, :-1].masked_fill(ids[:, :-1] == IGNORE_TARGET, 0)
        optimizer.param_groups[0]['lr'] = SETTINGS.learning_rate_for_update(step)
        losses.append(update(model, optimizer, scaler, (inputs, ids[:, 1:])))
        counts.append(sum(len(s) - 1 for s in sequences))
        for line in sorted(line for text in batch for line in text.splitlines(keepends=True)):
            digest.update(line.encode())
    return dict(targets=counts, losses=losses, line_sha256=digest.hexdigest())


def main():
    """Save development generations, ordinary suffix loss and matched training exposure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('condition', choices=('related', 'shuffled'))
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Choose a positive number of updates.')
    base = torch.load(args.snapshot, map_location='meta', weights_only=True, mmap=True)
    step = base['step'] if base['kind'] == 'best' else base['progress']['step']
    path = args.snapshot.with_name(f'lists-{args.condition}-{step}-{args.steps}.json')
    if path.exists():
        raise FileExistsError(path)
    meta, tokenizer, model, optimizer, scaler = training_copy(args.snapshot, TOKENIZER)
    groups = families(tokenizer)
    bundle = inspect_bundle(**PretrainConfig().pack_dirs(), stop_event=Event(),
                            context_length=meta['settings']['context_length'])
    if bundle.manifest_sha256 != meta['manifest_sha256']:
        raise ValueError('Expected the original pretraining data.')
    validation = bundle.open_training(Event(), verify_shards=False).validation
    start = perf_counter()
    batches = lessons(groups, args.steps, args.condition == 'shuffled')
    result = train(model, optimizer, scaler, tokenizer, batches)
    del optimizer, scaler
    result.update(step=step, condition=args.condition, training_seconds=perf_counter() - start,
                  families=len(groups), base_sha256=_sha256(args.snapshot), tokenizer_sha256=meta['tokenizer_sha256'])
    model.eval()
    with torch.inference_mode(), autocast():
        quality = context_quality(model, validation, tokenizer.control_token_ids['<END_OF_DOCUMENT>'])
    result['suffix_nll'] = quality['suffix_nll']
    result.update(evaluate(model, tokenizer, final=False))
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    with path.open('x') as stream:
        stream.write(payload + '\n')
    print(path, result['suffix_nll'], result['matches'], '/', len(result['items']))


if __name__ == '__main__':
    main()
