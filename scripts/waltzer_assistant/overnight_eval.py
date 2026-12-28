"""Freeze two panels with prepare ROOT WORK; sample CHECKPOINT WORK [--panel confirm].

Use dev for selection. Compare the selected checkpoint and its parent on confirm.
New reservations are relative to this study, not a guarantee of historical novelty.
Review public replies in context; format, overlap and withholding a call do not prove usefulness.
"""

import argparse
import json
import operator
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
from pathlib import Path

from conversation_pack import normalized
from foundation_data import _rows
from open_trace_eval import word_f1
from shared import decoding
from tool_calling import framing, inference, turn
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256


def rows(path):
    """Stream an existing JSONL split without rewriting its examples."""
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def questions(row):
    """Extract user messages without supplying the reference replies at inference."""
    return [m['content'] for m in row['messages'] if m['role'] == 'user']


def regression(row, category, **fields):
    """Preserve the source ID for comparisons with earlier experiments."""
    return {'id': row['id'], 'source': row['source'], 'category': category,
            'status': 'regression', 'questions': questions(row), **fields}


def matched(root, study):
    """Keep the original comparison prompts verbatim. Attach references only for scoring."""
    keys = {row['id']: row for task in ('reading', 'format') for row in rows(study / task / 'dev.jsonl')}
    for case in rows(root / 'smol-chat-eval-20261228/prompts.jsonl'):
        case.update(status='regression', source='smol-chat-eval-20261228')
        if case['category'] in ('reading', 'instructions'):
            key = keys[case['id']]
            field = 'references' if case['category'] == 'reading' else 'conditions'
            case[field] = key[field]
        yield case


def common(root, study, panel):
    """Replay real follow-ups, not the original assistants' answers. Control menu position and availability."""
    dev = panel == 'dev'
    split = 'dev' if dev else 'blind'
    # Two-turn requests selected for variety and follow-ups usable without a specific gold reply.
    indices = {0, 2, 5, 8, 9, 12, 14, 21} if dev else {0, 2, 5, 9, 13, 19, 20, 24}
    pairs = (r for r in rows(root / 'conversation-20261227' / f'{split}.jsonl') if len(r['messages']) == 3)
    for i, row in enumerate(pairs):
        if i in indices:
            yield regression(row, 'dialogue')

    counts = Counter()
    for row in _rows(root / 'assistant-rd-20261225/external', 'svamp', 'test'):
        kind = row['Type']
        counts[kind] += 1
        if counts[kind] in (range(1, 4) if dev else range(4, 7)):
            yield {'id': row['ID'], 'source': 'svamp-test', 'category': 'arithmetic', 'operation': kind,
                   'status': 'regression', 'questions': [row['question_concat'] + ' Give just the number.'],
                   'answer': row['Answer']}

    for row in islice(rows(study / 'menus' / f'{panel}.jsonl'), 8):
        menu = row['tools']
        for variant, tools in [('original', menu), ('rotated', menu[1:] + menu[:1]), ('missing', row['absent'])]:
            case = regression(row, 'tools', tools=tools, variant=variant, pair=row['id'],
                              expected=None if variant == 'missing' else row['expected'])
            yield {**case, 'id': f"{row['id']}:{variant}"}


def ownership():
    """Switch who owns each fact, keeping the follow-up identical within each pair."""
    for i, (statement, question, a, b) in enumerate([
        ('I ordered {answer} and my brother ordered {other}.', 'What did I order?', 'tea', 'coffee'),
        ('My bag is {other} and your bag is {answer}.', 'What color is your bag?', 'red', 'green'),
        ('I work in {answer}. My sister works in {other}.', 'Where do I work?', 'Bath', 'York'),
        ('I play the {other} and you play the {answer}.', 'Which instrument do you play?', 'flute', 'violin'),
    ]):
        for answer, other in ((a, b), (b, a)):
            yield {'id': f'owner-{i}-{answer}', 'pair': f'owner-{i}', 'source': 'local', 'status': 'new',
                   'category': 'ownership', 'questions': [statement.format(answer=answer, other=other), question],
                   'references': [[], [answer]]}


def confirmation(root, study, dev):
    """Mix existing regression checks with new case pairs and unused test chats."""
    yield from common(root, study, 'confirm')
    yield from ownership()
    for row in islice(rows(study / 'reading/confirm.jsonl'), 8):
        yield regression(row, 'reading', references=row['references'])
    for row in islice(rows(study / 'format/check.jsonl'), 8):
        yield regression(row, 'instructions', conditions=row['conditions'])
    reserve = (r for r in rows(study / 'reserve.jsonl') if len(r['messages']) == 1 and questions(r)[0].isascii())
    for row in islice(reserve, 8):
        yield regression(row, 'reserve')

    # Draw additional multi-turn test dialogues outside the earlier SmolTalk selections.
    seen = {normalized(q) for case in dev for q in case['questions']}
    for split in ('practice', 'reserve', 'sealed', 'everyday', 'everyday-check', 'everyday-sealed'):
        for prior in rows(study / f'{split}.jsonl'):
            seen.update(map(normalized, questions(prior)))
    for split in ('smol-questions', 'smol-talk'):
        for prior in rows(root / f'lfm3-live-20261226/targeted/prompts/{split}.jsonl'):
            seen.update(map(normalized, prior['prompts']))
    selected = 0
    for i, row in enumerate(_rows(root / 'assistant-rd-20261225/sources', 'smol-smoltalk', 'test')):
        if row['source'] != 'smol-magpie-ultra-short':
            continue
        users = questions(row)[:2]
        if len(users) != 2 or any(not 12 <= len(q) <= 320 or normalized(q) in seen for q in users):
            continue
        yield {'id': f'smol-test:{i}', 'category': 'dialogue', 'source': row['source'],
               'status': 'new', 'questions': users}
        seen.update(map(normalized, users))
        selected += 1
        if selected == 10:
            return
    raise ValueError('Insufficient unused SmolTalk test dialogues')


def prepare(root, work):
    """Freeze disjoint opening prompts before building any training pools."""
    study = root / 'release-study-20261227'
    dev = [*matched(root, study), *common(root, study, 'dev')]
    confirm = list(confirmation(root, study, dev))
    first = {normalized(c['questions'][0]) for c in dev}
    if first.intersection(normalized(c['questions'][0]) for c in confirm):
        raise ValueError('Shared initial request across panels')
    work.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, cases in [('dev', dev), ('confirm', confirm)]:
        if len({c['id'] for c in cases}) != len(cases):
            raise ValueError(f'Duplicate case ID in {name}')
        path = work / f'{name}.jsonl'
        data = ''.join(json.dumps(case, ensure_ascii=False) + '\n' for case in cases).encode()
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f'Refusing to change frozen {path}')
        path.write_bytes(data)
        manifest[name] = {'sha256': _sha256(path), 'cases': len(cases),
                          'case_status': Counter(c['status'] for c in cases),
                          'turns': Counter(c['category'] for c in cases for _ in c['questions'])}
    (work / 'panels.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


def format_ok(text, conditions):
    """Measure only the explicit constraints, never the correctness of the answer."""
    text = text.strip()
    if not re.search('[a-zA-Z]', text):
        return False
    # Match the frozen format panel's definitions, not the example bullet character.
    counts = {'bullets': len(re.findall(r'(?m)^[ \t]*[*+-][ \t]+\S', text)), 'words': len(text.split()),
              'placeholders': len(re.findall(r'\[[^\[\]\r\n]*[a-zA-Z][^\[\]\r\n]*\]', text)),
              'angle_title': bool(re.search(r'<<[^<>\r\n]*[a-zA-Z][^<>\r\n]*>>', text)),
              'lowercase': text.islower()}
    for rule in conditions:
        kind, value = rule['kind'], rule['value']
        if kind == 'suffix':
            ok = text.endswith(value)
        elif kind == 'postscript':
            ok = bool(re.search(r'(?m)^[ \t]*' + re.escape(value) + r'[ \t]+\S', text))
        else:
            if kind == 'word_occurrences':
                counts[kind] = len(re.findall(r'\b' + re.escape(rule['word']) + r'\b', text, re.IGNORECASE))
            ok = {'eq': operator.eq, 'ge': operator.ge, 'lt': operator.lt}[rule['op']](counts[kind], value)
        if not ok:
            return False
    return True


def mechanical(case, index, text, call):
    """Empty text (including unreachable turns) scores zero on every applicable text metric."""
    if 'expected' in case:
        if case['expected'] is None:
            return {'answered_without_call': bool(text) and call is None}
        return {'call_exact': call == case['expected']}
    if 'answer' in case:
        return {'number_exact': text == case['answer']}
    if 'conditions' in case:
        return {'format': bool(text) and format_ok(text, case['conditions'])}
    if 'references' in case and (refs := case['references'][index]):
        return {'reference_exact': normalized(text) in map(normalized, refs),
                'word_f1': max(word_f1(text, ref) or 0. for ref in refs)}
    return {}


def rollout(assistant, case, seed):
    """Use matched sampling and feed the model its own replies. Never execute calls."""
    history, turns = [], []
    blocked = False
    for i, question in enumerate(case['questions']):
        key = f"{seed}:{i}:{case.get('pair', case['id'])}"
        draw = int.from_bytes(sha256(key.encode()).digest()[:8], 'big')
        history.append({'role': 'user', 'content': question})
        response = {'error': 'unreachable'}
        if not blocked:
            try:
                response = assistant.reply(history, tools=case.get('tools'), settings=ReplySettings(seed=draw))
            except (ValueError, FloatingPointError) as error:
                response = {'error': str(error)}
        text = (response.get('content') or '').strip()
        call = response.get('tool_call')
        error = response.get('error')
        if not error and not text and not call:
            error = 'empty reply'
        if call and not case.get('expected'):
            error = 'unexpected tool call'
        scores = mechanical(case, i, '' if error else text, None if error else call)
        turns.append({'user': question, 'seed': draw, 'error': error, 'content': response.get('content'),
                      'tool_call': call, 'scores': scores,
                      'thought_started': 'thinking' in response or 'thinking_complete' in response,
                      'thought_closed': 'thinking' in response or response.get('thinking_complete', False),
                      'review': 'failure' if error else 'exact' if case.get('expected') else 'manual'})
        blocked = bool(error or call)
        if not blocked:
            history.append({'role': 'assistant', 'content': response['content']})
    return {**case, 'turns': turns}


def summary(results):
    """Report exact decisions separately from response format and manual judgements."""
    metrics = defaultdict(list)
    reviews = Counter()
    thoughts = Counter()
    for case in results:
        for item in case['turns']:
            reviews[item['review']] += 1
            thoughts['started'] += item['thought_started']
            thoughts['closed'] += item['thought_closed']
            for key, value in item['scores'].items():
                metrics[f"{case['category']}/{key}"].append(value)
    return {'review': reviews, 'thoughts': thoughts,
            'mechanical': {k: {'n': len(v), 'mean': sum(v) / len(v)} for k, v in metrics.items()}}


def sample(checkpoint, work, panel, seed):
    """Resume at case boundaries only when the inputs and generation settings still match."""
    if checkpoint.name == 'latest.pt':
        raise ValueError('Use a frozen checkpoint, not latest.pt')
    path = work / f'{panel}.jsonl'
    digest = _sha256(path)
    if digest != json.loads((work / 'panels.json').read_bytes())[panel]['sha256']:
        raise ValueError('Panel changed since preparation')
    cases = list(rows(path))
    identity = {'checkpoint': _sha256(checkpoint), 'panel': digest, 'seed': seed,
                'settings': asdict(ReplySettings()), 'driver': _sha256(Path(__file__)),
                'code': {m.__name__: _sha256(Path(m.__file__)) for m in (decoding, inference, framing, turn)}}
    output = work / 'results' / f"{checkpoint.stem}-{identity['checkpoint'][:16]}-{panel}-{seed}.json"
    output.parent.mkdir(exist_ok=True)
    report: dict = json.loads(output.read_bytes()) if output.exists() else {'identity': identity, 'results': []}
    results = report['results']
    if report['identity'] != identity or [r['id'] for r in results] != [c['id'] for c in cases[:len(results)]]:
        raise ValueError(f'Cannot resume mismatched {output}')
    if len(results) < len(cases):
        assistant = Assistant.from_checkpoint(checkpoint)
        temporary = output.with_suffix('.tmp')
        for case in islice(cases, len(results), None):
            results.append(rollout(assistant, case, seed))
            report['summary'] = summary(results)
            temporary.write_text(json.dumps(report, ensure_ascii=False))
            temporary.replace(output)
            print(f"{len(results)}/{len(cases)} {case['id']}", flush=True)
    print(output, json.dumps(report['summary'], indent=2))


def main():
    """Keep preparation separate from any CUDA inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare')
    build.add_argument('root', type=Path)
    build.add_argument('work', type=Path)
    run = commands.add_parser('sample')
    run.add_argument('checkpoint', type=Path)
    run.add_argument('work', type=Path)
    run.add_argument('--panel', choices=('dev', 'confirm'), default='dev')
    run.add_argument('--seed', type=int, default=281228)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.root, args.work)
    else:
        sample(args.checkpoint, args.work, args.panel, args.seed)


if __name__ == '__main__':
    main()
