"""Compare explicit counterfactual catalog pairs to fresh requests at equal update budgets.

uv run --locked python scripts/waltzer_assistant/binding_plan.py "$lab"
For a spaced parent, convert each plan with word_boundaries.py before training.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from random import Random

from lesson_plan import BATCH, Plan, original_calls
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

_BLOCKS = 80


def _split(tokens, delimiter):
    """Split fields on control IDs, never on guessed text separators."""
    fields = [[]]
    for token in tokens:
        if token == delimiter:
            fields.append([])
        else:
            fields[-1].append(token)
    return fields


def _first_action(row, ids):
    """Keep exactly the original user turn and first proposal through EXECUTE, with no fictitious answer."""
    seq = row['tokens']
    start = seq.index(ids['<USER>'])
    first = seq.index(ids['<TOOL_CALL>'])
    end = seq.index(ids['<EXECUTE>'])
    name, *args = _split(seq[first + 1:end], ids['<DELIMETER>'])
    target = None
    distractors = []
    pos = 0
    while pos < start:
        stop = seq.index(ids['<TOOL_END>'], pos) + 1
        item = seq[pos:stop]
        params = item.index(ids['<PARAMS>'])
        if item[1:params] == name:
            cut = item.index(ids['<DESCRIPTION>'])
            keys = _split(item[params + 1:cut], ids['<DELIMETER>'])
            if target is not None or len(keys) != len(args):
                raise ValueError('Ambiguous operation or argument count')
            target = item[:params + 1], keys, item[cut:]
        else:
            distractors.append(item)
        pos = stop
    if target is None:
        raise ValueError('Missing declaration')
    if not distractors or len(args) > 3 or len({tuple(a) for a in args}) != len(args):
        return None
    return target, distractors, seq[start:first], name, args


def _view(action, width, style, ids, rng):
    """Order the same operation and its argument values together, independently of mention order."""
    (heading, keys, description), others, question, name, args = action
    slots = rng.sample(others, width - 1)
    location = rng.randrange(width)
    order = list(range(len(keys)))
    rng.shuffle(order)
    delim = ids['<DELIMETER>']

    def render(reverse):
        """Only the declaration permutation or the menu rotation differs across the pair."""
        fields = order[::-1] if reverse and style == 'fields' else order
        declaration = list(heading)
        call = [ids['<TOOL_CALL>'], *name]
        for i in fields:
            if len(declaration) > len(heading):
                declaration.append(delim)
            declaration.extend(keys[i])
            call.extend([delim, *args[i]])
        call.append(ids['<EXECUTE>'])
        tools = slots.copy()
        tools.insert(location, declaration + description)
        if reverse and style == 'menu':
            tools = tools[1:] + tools[:1]  # Even a middle target must move.
        prefix = [*chain.from_iterable(tools), *question]
        return {'tokens': prefix + call, 'loss_mask': [False] * len(prefix) + [True] * len(call)}
    return render


def _pool(lab, ids):
    """Stratify a new uniform sample of v3 by arity, not by development performance."""
    pools = {1: [], 2: [], 3: []}
    target = {1: 20, 2: 26, 3: 4}
    replay = []
    for row in original_calls(lab, 82000, 6749):
        if len(replay) < _BLOCKS * 15 * BATCH:
            replay.append(row)
            continue
        candidate = _first_action(row, ids)
        if candidate:
            arity = len(candidate[-1])
            if len(pools[arity]) < _BLOCKS * target[arity] * BATCH:
                pools[arity].append(candidate)
    sizes = {k: len(v) for k, v in pools.items()}
    if sizes != {k: _BLOCKS * n * BATCH for k, n in target.items()}:
        raise ValueError(f'Not enough distinct examples: {sizes}')
    print('Fresh pools by number of fields', sizes, len(replay), flush=True)
    return pools, replay


def _assistant_replay(lab):
    """Rotate through established assistant material identically for both forks."""
    path = lab / 'transfer.jsonl'
    if _sha256(path) != json.loads(path.with_suffix('.json').read_bytes())['sha256']:
        raise ValueError('Transfer source changed')
    with path.open() as stream:
        for line in stream:
            name, rows = json.loads(line)
            if name != 'v3':
                yield name, rows


def prepare(lab):
    """Use the same first three questions per batch. Rotate them or spend the next three on fresh ones."""
    ids = Tokenizer.load(lab / 'base/tokenizer.json').control_token_ids
    pools, replay = _pool(lab, ids)
    general = _assistant_replay(lab)
    rng = Random(9472)
    counts = Counter()
    with ExitStack() as stack:
        matched = Plan(lab, 'matched', stack)
        fresh = Plan(lab, 'varied', stack)
        for _ in range(_BLOCKS):
            block = ['v3'] * 15 + ['general'] * 35 + [1] * 20 + [2] * 26 + [3] * 4
            rng.shuffle(block)
            for task in block:
                if task in ('v3', 'general'):
                    label, batch = ('v3', [replay.pop() for _ in range(BATCH)]) if task == 'v3' else next(general)
                    for plan in (matched, fresh):
                        plan.add(label, batch)
                    continue
                cases = []
                pool = pools[task]
                style = 'menu' if task == 1 else 'fields'
                for _ in range(BATCH // 2):
                    a, b = pool.pop(), pool.pop()
                    width = rng.randint(2, min(5, len(a[1]) + 1, len(b[1]) + 1))
                    paired = _view(a, width, style, ids, rng)
                    other = _view(b, width, style, ids, rng)
                    first = paired(False)
                    cases.extend([(first, first), (paired(True), other(False))])
                    counts[task, width] += 1
                rng.shuffle(cases)
                matched.add(style, [p for p, _ in cases], shared=False)
                fresh.add(style, [q for _, q in cases], shared=False)
        matched.finish()
        fresh.finish()
    print('Matched catalog contrasts by kind and width', counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
