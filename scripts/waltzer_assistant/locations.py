"""Score story endings, pick-up locations and matched object queries without generating actions.

snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_assistant/locations.py "$snapshot"
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from model_tokenizer import Tokenizer
import torch

from pretraining.train_tokenizer import TOKENIZER
from pretraining.config import PROBE_DATA
from shared.config import checkpoint_config
from shared.model import LanguageModel
from shared.precision import autocast
from tool_calling.prepare_data import _sha256


DATA = PROBE_DATA / 'entity-tracking-emnlp'
SOURCE = ('https://github.com/karolinadrozdz/entity_tracking_EMNLP/tree/'
          '8bd6c7832e6a3caa87727f6c5cae92493593d037/model_results/results_pythia')
HASHES = {
    'standard': '1388017a40d1eb1e8bb4daa243de51d6c0bb4d699c9833ca86390245a724912a',
    'pseudo': '654563050b9cbbcbe3124a4d481e0a950a049a09b75e33039898de4e86aea78b',
    'improbable': '0c17199acc438953dbb51051dd29bcc4c3ecd9750581d966114e7f6174bfff0b',
}
LOCATION = re.compile(r'\b(?:drawer|bag|basket|box)\b')


def _pair(story, prefix, locations, complexity, focus, correct):
    """Recover the first two objects' current locations, not their initial containers."""
    first = re.search(r'She picked up (?:an? )?(\w+) and carefully ', story)
    second = re.search(r'noticed (?:an? )?(\w+)\b', story)
    query = re.search(r'Later, \w+ picked up the (\w+) from the$', prefix)
    if not first or not second or not query or len(locations) != {3: 5, 4: 4, 5: 6}[complexity]:
        raise ValueError('Unexpected story template.')
    objects = first[1], second[1]
    # C3 moves both out of one container. C4 and C5 leave the first in place.
    answers = (locations[2], locations[4]) if complexity == 3 else (locations[0], locations[2])
    if objects[0] == objects[1] or answers[0] == answers[1]:
        raise ValueError('Object swap must change both the query and the correct location.')
    if focus in (0, 1) and (query[1] != objects[focus] or correct != answers[focus]):
        raise ValueError('Derived object or location disagrees with the supplied ending.')
    for i, obj in enumerate(objects):
        prompt = prefix[:query.start(1)] + obj + prefix[query.end(1):]
        yield prompt, answers[i], answers[1 - i]

    if complexity == 3:
        # Both items start together. Swap only which item moves, not the destinations.
        moves = list(re.finditer(r'moved the (\w+) from the', story))
        if tuple(m[1] for m in moves) != objects or len(set(locations[::2])) != 3:
            raise ValueError('Expected two moves from one container to distinct destinations.')
        if not locations[0] == locations[1] == locations[3]:
            raise ValueError('The two objects must start in the same container.')
        a, b = moves
        swapped = story[:a.start(1)] + b[1] + story[a.end(1):b.start(1)] + a[1] + story[b.end(1):]
        for i, obj in enumerate(objects):
            prompt = swapped + prefix[len(story):query.start(1)] + obj + prefix[query.end(1):]
            yield prompt, answers[1 - i], answers[i]


def _cases(name):
    """Read only prompt pairs and identifiers from the pinned local results table."""
    path = DATA / f'{name}.csv'
    if _sha256(path) != HASHES[name]:
        raise ValueError(f'Unexpected dataset hash: {path}')
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            complexity, focus = int(row['complexity']), int(row['focus_object_index'])
            head, good = row['prompt_good'].rsplit(' from the ', 1)
            other, bad = row['prompt_bad'].rsplit(' from the ', 1)
            correct, foil = good.split(' ', 1)[0], bad.split(' ', 1)[0]
            if head != other or correct == foil or not all(map(LOCATION.fullmatch, (correct, foil))):
                raise ValueError(f'Invalid prompt pair in {name} at line {reader.line_num}')
            prefix = head + ' from the'
            story, _ = head.rsplit('Later, ', 1)
            locations = LOCATION.findall(story)
            recent = locations[::-1]
            if correct not in recent:
                raise ValueError(f'Unmentioned answer in {name} at line {reader.line_num}')
            record = dict(complexity=complexity, focus_object_index=focus, story_num=int(row['story_num']),
                          correct=correct, foil=foil, foil_mentioned=foil in recent,
                          correct_more_recent=foil not in recent or recent.index(correct) < recent.index(foil))
            queries = list(_pair(story, prefix, locations, complexity, focus, correct)) if complexity >= 3 else []
            yield record, (prefix, good, bad), queries


def _paths(tokenizer, choices):
    """Share a causal forward path when an answer ends before two continuations diverge."""
    for prefix, endings in choices.items():
        left = tokenizer.encode(prefix)
        paths = []
        for ending in sorted(endings, key=len, reverse=True):
            suffix = tokenizer.encode(' ' + ending)
            ids = tokenizer.encode(prefix + ' ' + ending)
            word = tokenizer.encode(' ' + ending.split(' ', 1)[0])
            if not left or not word or ids != left + suffix or suffix[:len(word)] != word:
                raise ValueError('Unstable BPE boundary before location.')
            for tokens, targets in paths:
                if len(ids) <= len(tokens) and ids[:-1] == tokens[:len(ids) - 1]:
                    break
            else:
                tokens, targets = ids, []
                paths.append((tokens, targets))
            targets.append(((prefix, ending), suffix))
        for tokens, targets in paths:
            yield tokens[:-1], len(left) - 1, targets


def _batch(model, paths, scores):
    """Project only real prediction positions. Greedy hits require every reference subword."""
    width = len(paths[0][0])
    ids, rows, positions, indices, labels, keys, sizes = [], [], [], [], [], [], []
    for row, (tokens, start, targets) in enumerate(paths):
        ids.append(tokens + [0] * (width - len(tokens)))
        for key, suffix in targets:
            keys.append(key)
            sizes.append(len(suffix))
            indices.extend(range(len(rows), len(rows) + len(suffix)))
            labels.extend(suffix)
        rows.extend([row] * (len(tokens) - start))
        positions.extend(range(start, len(tokens)))
    batch = torch.tensor(ids, device='cuda')
    where = torch.tensor(rows, device='cuda'), torch.tensor(positions, device='cuda')
    index = torch.tensor(indices, device='cuda')
    answers = torch.tensor(labels, device='cuda')
    with autocast():
        logits = model.scores(batch, model.hidden(batch), where).float()
    logp = logits.log_softmax(dim=1)[index, answers]
    hit = logits.argmax(dim=1)[index] == answers
    values = torch.stack((logp, hit), dim=1)
    totals = torch.segment_reduce(values, 'sum', lengths=torch.tensor(sizes, device='cuda'), unsafe=True)
    for key, size, (score, hits) in zip(keys, sizes, totals.tolist(), strict=True):
        scores[key] = score, hits == size


@torch.inference_mode()
def evaluate(model, tokenizer, name):
    """Return correct-minus-foil log probabilities in nats, in original CSV order."""
    cases = list(_cases(name))
    if len(cases) != 550 or sum(bool(pair) for _, _, pair in cases) != 450 or sum(
            len(pair) == 4 for _, _, pair in cases) != 100:
        raise ValueError(f'Unexpected number of stories or object pairs in {name}.')
    choices = defaultdict(dict)
    for row, (prefix, good, bad), queries in cases:
        choices[prefix].update(dict.fromkeys((good, bad, row['correct'], row['foil'])))
        for prompt, answer, foil in queries:
            choices[prompt].update(dict.fromkeys((answer, foil)))
    paths = sorted(_paths(tokenizer, choices), key=lambda path: len(path[0]), reverse=True)
    if len(paths[0][0]) > model.embeddings.context_length:
        raise ValueError('Location probe exceeds model context.')
    scores = {}
    start = 0
    while start < len(paths):
        size = max(1, 4096 // len(paths[start][0]))
        _batch(model, paths[start:start + size], scores)
        start += size

    def margin(prompt, answer, foil):
        """Compare the two sequenced completions after an identical prefix."""
        return scores[prompt, answer][0] - scores[prompt, foil][0]

    rows = []
    for row, ending, queries in cases:
        prefix = ending[0]
        row.update(ending_margin=margin(*ending), location_margin=margin(prefix, row['correct'], row['foil']),
                   location_hit=scores[prefix, row['correct']][1])
        if queries:
            results = [dict(correct=answer, margin=margin(prompt, answer, foil), hit=scores[prompt, answer][1])
                       for prompt, answer, foil in queries]
            row['pair'] = results[:2]
            if len(results) == 4:
                row['swapped_moves'] = results[2:]
        rows.append(row)
    return rows


def _checkpoint(path):
    """Reject a latest.pt replaced between hashing and opening its memory map."""
    before = path.stat()
    digest = _sha256(path)
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    after = path.stat()
    if (before.st_ino, before.st_ctime_ns) != (after.st_ino, after.st_ctime_ns):
        raise ValueError(f'Checkpoint changed while opening: {path}')
    return saved, digest


def main():
    """Write one exclusive local report for the snapshot or its assistant adaptation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--adapted', type=Path)
    args = parser.parse_args()
    state, base_hash = _checkpoint(args.snapshot)
    meta = state['metadata']
    base_step = state['step'] if state['kind'] == 'best' else state['progress']['step']
    step, model_hash, checkpoint = base_step, base_hash, args.snapshot
    digest = _sha256(TOKENIZER)
    if digest != meta['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer for this snapshot.')
    if args.adapted:
        checkpoint = args.adapted / 'latest.pt'
        state, model_hash = _checkpoint(checkpoint)
        identity = state['identity']
        if (identity['format'], identity['version'], identity['base_sha256'], identity['tokenizer_sha256']) != (
                'waltzer-assistant', 1, base_hash, digest):
            raise ValueError('Assistant checkpoint does not match this base snapshot.')
        step = state['step']
    output = checkpoint.parent / f'locations-{step}.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    tokenizer = Tokenizer.load(TOKENIZER)
    if tokenizer.vocab_size != meta['vocab_size']:
        raise ValueError('Wrong tokenizer vocabulary size.')
    model = LanguageModel(meta['vocab_size'], checkpoint_config(meta['settings'])).cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    del state
    report = dict(snapshot=str(args.snapshot), base_sha256=base_hash, base_step=base_step,
                  checkpoint=str(checkpoint), model_sha256=model_hash, step=step, tokenizer_sha256=digest,
                  source=SOURCE, csv_sha256=HASHES, tasks={name: evaluate(model, tokenizer, name) for name in HASHES})
    text = json.dumps(report, allow_nan=False)
    with output.open('x') as stream:
        stream.write(text + '\n')


if __name__ == '__main__':
    main()
