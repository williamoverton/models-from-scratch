"""Contrast ordinary operation names with ephemeral handles on identical task pairs.

Usage: uv run --locked python scripts/waltzer_assistant/rebinding_plan.py LAB
Requires the prepared followup-words plan. Both arms use the same short histories.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from random import Random

from availability_pairs import (
    _FILTER,
    _UNAVAILABLE,
    _terms,
    public_requests,
    single_requests,
)
from conversation_plan import _call
from external_transfer import menus
from lesson_plan import Plan, encode, original_calls
from model_tokenizer.tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_row


def _candidates(lab, tokenizer):
    """Use only ordinary, literal-argument training requests. No source responses are reused."""
    yield from public_requests(lab)
    # Different corpora sometimes assign the exact same label to unrelated work.
    # Apply the public panel exclusion to the fresh v3 draws too, not just to public chat.
    held_names, held_text, held_desc = set(), set(), set()
    for case, _ in menus(lab):
        held_names.add(case['messages'][1]['tool_call']['name'].casefold())
        held_text.add(' '.join(case['messages'][0]['content'].casefold().split()))
        held_desc.update(t['description'].casefold() for t in case['tools'])
    seen = Counter()
    for text, tool, values in single_requests(tokenizer, original_calls(lab, 100000, 429818)):
        name = tool['name']
        if (name.casefold() in held_names or tool['description'].casefold() in held_desc
                or ' '.join(text.casefold().split()) in held_text):
            continue
        if not name.startswith(('read_', 'list_', 'find_', 'get_', 'lookup_', 'fetch_')) or seen[name] >= 14:
            continue
        if _FILTER.search(text + ' ' + name + ' ' + tool['description']):
            continue
        if not 10 <= len(text) <= 225 or not 10 <= len(tool['description']) <= 175:
            continue
        if any(not v.strip() or len(v) > 40 or text.count(v) != 1 for v in values):
            continue
        seen[name] += 1
        yield text, tool, values


def _pool(lab, tokenizer, rng):
    """Keep one presentation per question. Match arity to remove a menu-size shortcut."""
    bins = defaultdict(list)
    seen = set()
    for text, tool, values in _candidates(lab, tokenizer):
        question = ' '.join(text.casefold().split())
        name = tool['name'].casefold()
        if (question in seen or name in question or name in tool['description'].casefold()
                or re.search('calculat|convert|comput', name, re.IGNORECASE) or len(values) not in (1, 2)):
            continue
        seen.add(question)
        item = text, tool, values
        bins[len(values)].append((item, _terms(item)))
        if min(len(bins[1]), len(bins[2])) >= 3600:
            break
    print('POOL', {k: len(v) for k, v in bins.items()}, 'functions',
          len({t['name'] for rows in bins.values() for ((_, t, _), _) in rows}), flush=True)
    for rows in bins.values():
        rng.shuffle(rows)
    return bins


def _pairs(bins, rng):
    """Every pair supplies two positives and an unrelated replacement for missing-operation controls."""
    for arity in (1, 2):
        rows = bins[arity]
        pending = rows.copy()
        while pending:
            first, used = pending.pop()
            for j in range(len(pending) - 1, max(-1, len(pending) - 81), -1):
                second, other = pending[j]
                if used.isdisjoint(other) and first[1]['name'] != second[1]['name']:
                    pending.pop(j)
                    break
            else:
                continue
            for replacement, words in rng.sample(rows, min(128, len(rows))):
                if (words.isdisjoint(used | other)
                        and replacement[1]['name'] not in {first[1]['name'], second[1]['name']}):
                    yield first, second, replacement
                    break


def _views(trio, rng):
    """Hold labels fixed while swapping descriptions. Repeat with original names following meaning."""
    handles = [f'{rng.choice(("route", "fn", "op", "entry"))}_{n}' for n in rng.sample(range(1000, 9999), 2)]
    field = rng.choice(('query', 'item', 'reference', 'input', 'subject', 'request'))
    jobs = []
    for target, (text, _, args) in enumerate(trio[:2]):
        missing = [0, 1]
        missing[target] = 2
        rng.shuffle(missing)
        for order in ([0, 1], [1, 0], missing):
            user = {'role': 'user', 'content': text}
            decline = {'role': 'assistant', 'content': rng.choice(_UNAVAILABLE)}
            pair = []
            for ephemeral in (False, True):
                tools = []
                for i, j in enumerate(order):
                    tool = trio[j][1]
                    labels = [field] if len(args) == 1 else tool['parameters']
                    name = handles[i] if ephemeral else tool['name']
                    tools.append({**tool, 'name': name, 'parameters': labels})
                response = decline
                if target in order:
                    call = {'name': tools[order.index(target)]['name'], 'arguments': args}
                    response = {'role': 'assistant', 'tool_call': call}
                pair.append({'tools': tools, 'messages': [user, response]})
            jobs.append(pair)
    rng.shuffle(jobs)
    return jobs


def prepare(lab):
    """Substitute the same 2,149 of 10,000 batches; the remaining 7,851 are byte-identical."""
    source = lab / 'followup-words.jsonl'
    if _sha256(source) != json.loads(source.with_suffix('.json').read_bytes())['sha256']:
        raise ValueError('History plan changed')
    rng = Random(230591)
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    pairs = list(_pairs(_pool(lab, tokenizer, rng), rng))
    rng.shuffle(pairs)
    if len(pairs) < 2149:
        raise ValueError(f'Insufficient disjoint training pairs: {len(pairs)}')
    stats, used, targets = Counter(), Counter(), set()
    with ExitStack() as stack, source.open() as stream:
        original = Plan(lab, 'named-words', stack)
        arbitrary = Plan(lab, 'rebound-words', stack)
        for line in stream:
            family, rows = json.loads(line)
            used[family] += 1
            # Keep all real short follow-ups; reduce repeated familiar service episodes.
            if family != 'v3' and not (family == 'episode' and used[family] % 2 == 0):
                original.add(family, rows)
                arbitrary.add(family, rows)
                continue
            trio = pairs.pop()
            used['new'] += 1
            used[f'arity{len(trio[0][2])}'] += 1
            targets.update(tool['name'] for _, tool, _ in trio[:2])
            views = _views(trio, rng)
            for k, plan in enumerate((original, arbitrary)):
                batch = []
                for pair in views:
                    case = pair[k]
                    if 'tool_call' in case['messages'][-1]:
                        batch.append(_call(tokenizer, case, stats))
                    else:
                        batch.append(spaced_row(tokenizer, 'decline', encode(tokenizer, case), stats))
                plan.add('routing', batch, shared=False)
        if used['new'] != 2149 or original.shared.digest() != arbitrary.shared.digest():
            raise ValueError('Unequal supervision outside the intended intervention')
        original.finish()
        arbitrary.finish()
    print('ROUTING', used, 'training functions', len(targets), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
