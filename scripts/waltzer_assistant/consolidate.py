"""Mix the selected assistant lessons without changing the decoder or the general base model.

Pass the chosen replay sources, e.g.:
uv run --locked python scripts/waltzer_assistant/consolidate.py "$lab" neighbour-words rebound-words
"""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

from availability_pairs import _FILTER
from foundation_data import turns
from lesson_plan import BATCH, Plan, _conversations, _pool, encode
from model_tokenizer import Tokenizer
from priority_plan import _replay
from support_lessons import _TASKS
from word_boundaries import spaced_row


def _once(lab, name):
    """Read only the existing training partition, once, with its manifest check."""
    pools = json.loads((lab / 'pool/manifest.json').read_bytes())['pools']
    count = sum(pools[f'train-{name}.jsonl']['counts'].values())
    return islice(_pool(lab, name), count)


def _read(lab, rng):
    """Pair questions of opposite answerability about exactly the same paragraph."""
    contexts = defaultdict(lambda: defaultdict(list))
    for label in ('span', 'missing'):
        for case in _once(lab, label):
            request, answer = case['messages']
            passage, question, instruction = request['content'].rsplit('\n', 2)
            if len(passage) <= 785 and not _FILTER.search(passage):
                contexts[passage][label].append((question, instruction, answer['content']))
    pairs = []
    for passage, by_label in contexts.items():
        for known, absent in zip(by_label['span'], by_label['missing'], strict=False):
            instruction = rng.choice((known[1], absent[1]))
            pair = [turns('ground', [(f'{passage}\n{q}\n{instruction}', a)])
                    for q, _, a in (known, absent)]
            rng.shuffle(pair)
            pairs.append(pair)
    rng.shuffle(pairs)
    print('GROUND pairs available', len(pairs), flush=True)
    for pair in pairs:
        yield from pair


def _binary(lab, rng):
    """Balance YES and NO without changing the questions or answer labels."""
    yes, no = (list(_once(lab, key)) for key in ('yes', 'no'))
    rng.shuffle(yes)
    rng.shuffle(no)
    for a, b in zip(yes, no, strict=False):
        yield a
        yield b


def _brief(lab, name, rng):
    """Preserve complete prior turns and explicit instructions, never truncate a target."""
    rows = []
    for case in _once(lab, name):
        messages = case['messages']
        q, a = messages[-2:]
        if len(a['content']) > 260 or len(q['content']) > 250:
            continue
        if not any('`' in m['content'] or _FILTER.search(m['content']) for m in messages):
            rows.append(case)
    rng.shuffle(rows)
    print('BRIEF', name, len(rows), flush=True)
    yield from rows


def prepare(lab, negatives, dialogue):
    """Twelve thousand updates in shuffled blocks, balanced by purpose rather than token volume."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    rng = Random(31891)
    # Use full stories at consolidation even when the earlier scaffold helped.
    replay = {
        'binding': (6, 'ordinary-words', {'v3', 'bind'}),
        'routing': (6, dialogue, {'routing'}),
        'catalog': (6, 'varied-words', {'menu', 'fields'}),
        'removal': (6, 'dispatch-words', {'public', 'removal'}),
        'absent': (7, negatives, {'contrast'}),
        'schema': (3, 'worked-words', {'fields'}),
        # A matching tool can be unnecessary even when its name and arguments are obvious.
        'evidence': (4, 'dispatch-words', {'availability'}),
        'decline': (1, 'transfer-words', {'decline'}),
        'history': (9, dialogue, {'episode', 'history'}),
        'school': (8, 'school-words', {'focus', 'school_plain', 'school_call'}),
        'symbolic': (4, 'assisted-words', {'digits', 'calculator', 'equation'}),
        'events': (6, 'fullstory-words', {f'babi{k}' for k in _TASKS}),
        'choices': (5, 'ordinary-words', {'common', 'story'}),
        'inference': (6, 'transfer-words', {'tracking', 'logic', 'quantity', 'entailment'}),
        'context': (4, 'dispatch-words', {'sentiment', 'state'}),
    }
    general = {'ground': (7, _read(lab, rng)), 'bool': (3, _binary(lab, rng)), 'short': (2, _conversations()),
               'chat': (4, _brief(lab, 'chat', rng)), 'dialogue': (2, _brief(lab, 'dialogue', rng)),
               'format': (1, _brief(lab, 'format', rng))}
    streams = {k: _replay(lab, source, kinds) for k, (_, source, kinds) in replay.items()}
    order = [k for k, (count, *_) in (replay | general).items() for _ in range(count)]
    stats = Counter()
    with ExitStack() as stack:
        plan = Plan(lab, 'combined-words', stack)
        for _ in range(120):
            rng.shuffle(order)
            for key in order:
                if key in streams:
                    plan.add(*next(streams[key]))
                else:
                    cases = general[key][1]
                    batch = [spaced_row(tokenizer, key, encode(tokenizer, next(cases)), stats) for _ in range(BATCH)]
                    plan.add(key, batch)
        plan.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('negatives', choices=('neighbour-words', 'distant-words'))
    parser.add_argument('dialogue', choices=('named-words', 'rebound-words'))
    args = parser.parse_args()
    prepare(args.lab, args.negatives, args.dialogue)
