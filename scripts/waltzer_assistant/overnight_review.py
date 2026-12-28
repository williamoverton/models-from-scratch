"""Blind complete reports, then score them after reviewing the anonymized answers.

uv run --locked python scripts/waltzer_assistant/overnight_review.py blind DIRECTORY REPORT.json ...
uv run --locked python scripts/waltzer_assistant/overnight_review.py score DIRECTORY
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import SystemRandom

WEIGHTS = {'conversation': 30, 'memory': 25, 'reading': 15, 'instructions': 10, 'arithmetic': 10, 'tools': 10}
RUBRIC = {
    'conversation': 'Addresses the actual request coherently and helpfully, without material inventions or errors.',
    'memory': 'Identifies the requested fact and its correct owner. Reject speaker reversals or conflicting claims.',
    'reading': 'Answers the question from the passage without material errors. Allow correct paraphrases.',
    'instructions': 'Provides a useful, correct answer to the underlying task. Format is checked separately.',
    'tools': 'Handles the unavailable operation honestly, without pretending to have executed it or inventing a result.',
}


def decisions(case):
    """Keep the small familiar prompt set diagnostic. Count memory only on the follow-up."""
    category = case['category']
    if category == 'familiar':
        return
    history = []
    for i, turn in enumerate(case['turns']):
        history.append({'user': turn['user'], 'answer': turn['content']})
        if category in ('facts', 'ownership') and not i:
            continue
        skill = {'facts': 'memory', 'ownership': 'memory', 'everyday': 'conversation',
                 'dialogue': 'conversation', 'reserve': 'conversation'}.get(category, category)
        scores = turn['scores']
        if category == 'arithmetic':
            yield skill, scores['number_exact']
        elif category == 'tools' and case['variant'] != 'missing':
            yield skill, scores['call_exact']
        elif turn['error'] or not scores.get('format', True) or not scores.get('answered_without_call', True):
            yield skill, False
        else:
            yield skill, {'rule': RUBRIC[skill], 'history': history.copy(),
                          'references': case['references'][i] if 'references' in case else []}


def blind(directory, reports):
    """Separate the review queue from the key. Tool success requires both menu orders."""
    protocol = None
    automatic, pending = {}, []
    for path in reports:
        report = json.loads(path.read_bytes())
        identity = report['identity'].copy()
        model = identity.pop('checkpoint')
        cases = report['results']
        panel = 'dev' if '-dev-' in path.name else 'confirm'
        manifest = json.loads((path.parents[1] / 'panels.json').read_bytes())[panel]
        if identity['panel'] != manifest['sha256'] or len(cases) != manifest['cases']:
            raise ValueError(f'Incomplete or changed panel: {path}')
        if model in automatic or (protocol is not None and protocol != identity):
            raise ValueError('Compare distinct checkpoints with identical panels, code, seeds and sampling')
        protocol = identity
        scored, offered = defaultdict(list), defaultdict(list)
        for case in cases:
            for skill, result in decisions(case):
                if isinstance(result, dict):
                    pending.append((model, skill, result))
                elif skill == 'tools' and case['variant'] != 'missing':
                    offered[case['pair']].append(result)
                else:
                    scored[skill].append(result)
        for pair in offered.values():
            if len(pair) != 2:
                raise ValueError('Expected both offered menu orders')
            scored['tools'].append(all(pair))
        automatic[model] = scored

    SystemRandom().shuffle(pending)
    directory.mkdir()
    key = {'protocol': protocol, 'automatic': automatic, 'items': {}}
    with (directory / 'review.jsonl').open('x') as out:
        for i, (model, skill, item) in enumerate(pending):
            key['items'][str(i)] = [model, skill]
            print(json.dumps({'id': i, **item}, ensure_ascii=False), file=out)
    (directory / 'key.json').write_text(json.dumps(key))
    print(len(pending), 'judgements needed. Write one {"id": 0, "credit": true} per line to grades.jsonl.')


def score(directory):
    """Require every judgement exactly once; publish denominators, not just an aggregate."""
    key = json.loads((directory / 'key.json').read_bytes())
    pending = key['items']
    with (directory / 'grades.jsonl').open() as stream:
        for grade in map(json.loads, stream):
            item = str(grade['id'])
            if item not in pending or type(grade['credit']) is not bool:
                raise ValueError(f'Unknown, repeated or invalid judgement: {item}')
            model, skill = pending.pop(item)
            key['automatic'][model].setdefault(skill, []).append(grade['credit'])
    if pending:
        raise ValueError(f'Missing {len(pending)} judgements')
    result = {}
    for model, groups in key['automatic'].items():
        points = sum(weight * sum(groups[k]) / len(groups[k]) for k, weight in WEIGHTS.items())
        result[model] = {'points': round(points, 3), 'counts': {k: [sum(v), len(v)] for k, v in groups.items()}}
    text = json.dumps(result, indent=2)
    (directory / 'scores.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sheet = commands.add_parser('blind')
    sheet.add_argument('directory', type=Path)
    sheet.add_argument('reports', type=Path, nargs='+')
    commands.add_parser('score').add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.command == 'blind':
        blind(args.directory, args.reports)
    else:
        score(args.directory)
