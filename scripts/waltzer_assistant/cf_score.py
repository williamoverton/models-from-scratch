"""Compare whole greedy turns and require all members of a contrast to be right.

uv run --locked python scripts/waltzer_assistant/cf_score.py "$lab" dev "$checkpoint"
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

from cf_plan import DEV_GROUPS, FAMILIES, completion, operation
from rollouts import observation, predict
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

# Overlapping contrasts deliberately share a denominator, not independent observations.
CONTRASTS = {
    'mapping': ('call', 'switch'),
    'need': ('call', 'given'),
    'availability': ('call', 'missing'),
    'ask_then_call': ('clarify', 'followup'),
    'fields': ('read', 'reorder', 'change', 'other'),
    'truth': ('judge', 'opposite'),
    'math': ('math', 'math_flip'),
    'rule': ('rule', 'rule_flip'),
    'track': ('track', 'track_flip'),
    'service_need': ('service', 'known', 'unsupported'),
    'service_fields': ('result', 'altered', 'reversed'),
    'service_joint': ('service', 'result', 'altered', 'reversed'),
}


def _groups(families, count):
    """Attach IDs outside the model input, preserving all examples in every group."""
    for name, group in families.items():
        for i in range(count):
            for case in group('dev', i):
                pair = case['task'] if name == 'semantics' else name
                yield {**case, 'pair': f'{pair}:{i}'}


def panel(lab, suite):
    """Keep confirmation separate from generated development and spent public panels."""
    if suite == 'dev':
        return list(_groups(FAMILIES, DEV_GROUPS))
    if suite == 'arithmetic':
        from cf_transfer import arithmetic
        return list(arithmetic())
    if suite == 'subtotal':
        from cf_subtotal import cases
        return list(cases())
    if suite == 'receipts':
        from cf_receipts import cases
        return list(cases())
    if suite == 'transfer':
        from cf_transfer import cases
        origin = json.loads((lab / 'origin.json').read_bytes())
        return list(cases(Path(origin['source']).parents[1]))
    if suite == 'extended':
        import cf_semantics
        import cf_services
        return list(_groups({'services': cf_services.group, 'semantics': cf_semantics.group}, DEV_GROUPS))
    if suite != 'blind':
        raise ValueError(suite)
    from cf_blind import cases
    return list(cases())


def _summary(rows):
    """Counts only: don't pool percentages or silently drop invalid or truncated turns."""
    result = {'n': len(rows)}
    for key in ('ok', 'valid', 'called', 'planned', 'unnecessary', 'literal', 'name', 'arguments',
                'exact_ids', 'equation_ok', 'subtotal_ok'):
        values = [row[key] for row in rows if key in row]
        if values:
            result[key] = [sum(values), len(values)]
    for key in ('tokens', 'overhead'):
        result[key] = sum(row[key] for row in rows)
    return result


def contrasts(rows):
    """Changing a required action and preserving it under reorder are different tests."""
    by_pair = defaultdict(list)
    for row in rows:
        if row['pair'] is not None:
            by_pair[row['pair']].append(row)
    scores = defaultdict(list)
    for key, group in by_pair.items():
        if len(group) < 2:
            raise ValueError(f'Incomplete contrast: {key}')
        scores['all'].append(all(row['ok'] for row in group))
        tasks = {r['task']: r for r in group}
        family = '+'.join(sorted(tasks))
        scores[family].append(all(row['ok'] for row in group))
        if len(tasks) == len(group):
            for name, required in CONTRASTS.items():
                if tasks.keys() >= set(required):
                    scores[name].append(all(tasks[t]['ok'] for t in required))
    return {k: [sum(v), len(v)] for k, v in scores.items()}


def evaluate(lab, checkpoint, suite, cases):
    """Keep checkpoint hashes, the exact prompt panel and each public outcome together."""
    start = monotonic()
    directory = lab / 'reports'
    directory.mkdir(exist_ok=True)
    name = f'{checkpoint.parent.name}-{checkpoint.stem}'
    dest = directory / f'{suite}-{name}.json'
    if checkpoint.name == 'latest.pt' or dest.exists():
        raise ValueError(f'Score a distinct immutable checkpoint once per panel: {dest}')
    digest = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    turns = predict(model, tokenizer, cases, limit=96)
    rows = []
    for case, turn in zip(cases, turns, strict=True):
        row = observation(case, turn)
        if 'tool_call' in case['target']:
            row['exact_ids'] = turn.tokens[turn.visible_start:] == completion(tokenizer, case['target'])
        if 'subtotal' in case:
            # Keep just correctness flags in the report, not internal model text.
            generated = turn.tokens[:turn.visible_start]
            for mode in ('equation', 'subtotal'):
                row[mode + '_ok'] = bool(generated) and generated == operation(tokenizer, {'plan': case[mode]})
        rows.append(row)
    by_task = defaultdict(list)
    for row in rows:
        by_task[row['task']].append(row)
    counts = {task: _summary(group) for task, group in by_task.items()}
    report = {'sha256': _sha256(checkpoint), 'panel': digest, 'rows': rows, 'total': _summary(rows),
              'tasks': counts, 'groups': contrasts(rows)}
    with dest.open('x') as f:
        json.dump(report, f, allow_nan=False)
    print('SCORED', suite, name, round(monotonic() - start, 1), 'seconds', report['total'], report['groups'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('suite', choices=('dev', 'extended', 'transfer', 'arithmetic', 'subtotal',
                                          'receipts', 'blind'))
    parser.add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    dataset = panel(args.lab, args.suite)
    for checkpoint in args.checkpoints:
        evaluate(args.lab, checkpoint, args.suite, dataset)
