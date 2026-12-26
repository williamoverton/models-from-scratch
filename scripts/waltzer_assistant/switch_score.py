"""Can the same request be routed differently when only the tool descriptions move?

Use --final only after freezing the assistant. No proposed tool is ever executed.
"""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from external_transfer import menus
from neighbour_panel import cases as neighbours
from score_assistant import answers, call_scores
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _public(lab):
    """Take two different real requests needing one value each. Never reuse either target."""
    pool = {}
    alternatives = {}
    for case, _ in menus(lab):
        user, msg = case['messages']
        call = msg['tool_call']
        if len(call['arguments']) != 1:
            continue
        name = call['name']
        tool = next(t for t in case['tools'] if t['name'] == name)
        if name.casefold() not in user['content'].casefold():
            pool[name] = (tool['description'], user['content'], call['arguments'][0])
            alternatives[name] = [t['name'] for t in case['tools'] if t['name'] != name]
    # APIGen alternatives come from non-overlapping topic sets. Use the two
    # corresponding queries as positive controls for the very same declarations.
    for name, others in alternatives.items():
        if name not in pool:
            continue
        for b in others:
            if b in pool and pool[name][0].casefold() != pool[b][0].casefold():
                yield pool.pop(name), pool.pop(b)
                break


def _related():
    """One record, two related counts. In the second layout the exact same terms occur in both definitions."""
    services = {}
    for case, _, _ in neighbours():
        action = case['messages'][1]['tool_call']
        desc = next(t['description'] for t in case['tools'] if t['name'] == action['name'])
        key = case['execution']['schema_id'], case['execution']['task_id']
        services.setdefault(key, []).append((desc, case['messages'][0]['content'], action['arguments'][0]))
    grouped = list(services.items())
    for (left, a), (right, b) in zip(grouped[::2], grouped[1::2], strict=True):
        if left[0] != right[0]:
            raise ValueError('Related counts must use the same register')
        for i, ((d, x, key), (e, y, other)) in enumerate(zip(a, b, strict=True)):
            question = y.replace(other, key)
            yield 'related', ((d, x, key), (e, question, key))
            # Both declarations now mention both quantities. Alternate which comes first.
            template = ('Included: {} Excluded: {}' if i % 2 else 'Excluded: {1} Included: {0}')
            yield 'contrast', ((template.format(d, e), x, key), (template.format(e, d), question, key))


def _terms(text):
    """A simple word-intersection baseline, without stemming or domain knowledge."""
    return set(re.findall('[a-z]{3,}', text.lower())) - {
        'what', 'the', 'can', 'could', 'you', 'please', 'for', 'with', 'this', 'given', 'how', 'and', 'that',
        'get', 'find', 'from', 'which', 'return', 'returns', 'provide', 'using', 'into', 'specified', 'specific',
    }


def _requests(tasks, final):
    """Fix labels, input fields and positions. Only the two description strings swap."""
    rng = Random(63428 if final else 84119)
    codes = iter(rng.sample(range(10000, 99999), len(tasks) * 2))
    assignments = {}
    for pair in tasks:
        # Reuse the same two labels for the related and excluded-word conditions.
        identity = tuple(text for _, text, _ in pair)
        if identity not in assignments:
            assignments[identity] = [f'svc_{next(codes)}', f'svc_{next(codes)}']
        names = assignments[identity]
        for which, (_, text, value) in enumerate(pair):
            words = _terms(text)
            margin = len(words & _terms(pair[which][0])) - len(words & _terms(pair[1-which][0]))
            for flip in (0, 1):
                tools = [{'name': name, 'parameters': ['value'], 'description': pair[i ^ flip][0]}
                         for i, name in enumerate(names)]
                call = {'name': names[which ^ flip], 'arguments': [value]}
                case = {'tools': tools, 'messages': [{'role': 'user', 'content': text},
                                                      {'role': 'assistant', 'tool_call': call}]}
                yield spaced_case(case), margin


def _sealed():
    """Load independently written services and opposite-label deduction pairs only at confirmation."""
    from sealed_transfer import deductions, services

    tasks = []
    for a, b, x, y, key in services():
        if a == b or x == y or x.count(key) != 1 or y.count(key) != 1:
            raise ValueError('Invalid service contrast')
        tasks.append(((a, x, key), (b, y, key)))
    problems = []
    for x, left, y, right in deductions():
        if x == y or {left, right} != {True, False}:
            raise ValueError('Invalid deduction contrast')
        for question, label in ((x, left), (y, right)):
            msg = {'role': 'user', 'content': question + ' Answer with YES or NO only.'}
            problems.append((spaced_case({'tools': [], 'messages': [msg]}), 'YES' if label else 'NO'))
    return tasks, problems


@torch.inference_mode()
def _clause_order(checkpoint):
    """Keep the words and label assignment fixed; test both orders of included and excluded properties."""
    dest = checkpoint.with_name(f'clauses-{checkpoint.stem}.json')
    if dest.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    tasks = [task for group, task in _related() if group == 'related']
    requests = []
    for case, _ in _requests(tasks, False):
        for included_first in (True, False):
            template = 'Included: {0} Excluded: {1}' if included_first else 'Excluded: {1} Included: {0}'
            tools = case['tools']
            menu = [{**tool, 'description': template.format(tool['description'], tools[1-i]['description'])}
                    for i, tool in enumerate(tools)]
            requests.append({**case, 'tools': menu})
    digest = sha256(json.dumps(requests, sort_keys=True).encode()).hexdigest()
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    with autocast():
        scores = call_scores(model, tokenizer, requests)
    groups = [scores[i:i+8] for i in range(0, len(scores), 8)]
    counts = {k: [sum(all(row[k] for row in group[s]) for group in groups)
                  for s in (slice(None, None, 2), slice(1, None, 2), slice(None))]
              for k in ('name_exact', 'call_exact')}
    with dest.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'panel': digest, 'scores': groups, 'counts': counts}, stream)
    print('CLAUSES', dest, digest[:12], len(groups), counts, flush=True)


@torch.inference_mode()
def evaluate(checkpoint, final):
    """Score both descriptions for both requests. A constant name or position cannot pass."""
    lab = checkpoint.parents[1]
    prefix = 'switch-final' if final else 'switch'
    dest = checkpoint.with_name(f'{prefix}-{checkpoint.stem}.json')
    if checkpoint.name == 'latest.pt' or dest.exists():
        raise ValueError('Use a distinct immutable checkpoint')
    if final:
        tasks, problems = _sealed()
        groups = ['independent'] * len(tasks)
    else:
        tasks, problems = list(_public(lab)), []
        groups = ['public'] * len(tasks)
        for group, task in _related():
            groups.append(group)
            tasks.append(task)
    cases, margins = zip(*_requests(tasks, final), strict=True)
    digest = sha256(json.dumps([cases, problems], sort_keys=True).encode()).hexdigest()
    model, tokenizer = load_assistant(lab, checkpoint)
    with autocast():
        scores = call_scores(model, tokenizer, cases)
        replies = answers(model, tokenizer, [x for x, _ in problems], budget=8) if problems else []
    rows, decisions = [], []
    for i in range(0, len(scores), 4):
        group = scores[i:i+4]
        metrics = {k: sum(r[k] for r in group) for k in ('call_started', 'name_exact', 'call_exact')}
        rows.append({'group': groups[i // 4], **metrics, 'name_all': metrics['name_exact'] == 4,
                     'all': metrics['call_exact'] == 4,
                     'switched': [all(r['call_exact'] for r in group[j:j+2]) for j in (0, 2)],
                     'margins': [margins[i], margins[i+2]]})
    for (_, target), reply in zip(problems, replies, strict=True):
        decisions.append({'target': target, 'ok': reply['stop'] and reply['text'] == target, **reply})
    counts = Counter()
    for row in rows:
        counts.update({k: v for k, v in row.items() if isinstance(v, int)})
    with dest.open('x') as out:
        json.dump({'sha256': _sha256(checkpoint), 'panel': digest, 'rows': rows, 'decisions': decisions}, out)
    print('SWITCH', dest, digest[:12], len(rows), counts, 'deductions', len(decisions), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--final', action='store_true')
    mode.add_argument('--clause-order', action='store_true', help='Paired development stress test, not the sealed panel')
    args = parser.parse_args()
    if args.clause_order:
        _clause_order(args.checkpoint)
    else:
        evaluate(args.checkpoint, args.final)
