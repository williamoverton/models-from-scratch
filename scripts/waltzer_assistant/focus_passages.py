"""Compare fresh SQuAD v2 questions with two branches from one answerable turn.

python scripts/waltzer_assistant/focus_passages.py FORK OLD reserve
python scripts/waltzer_assistant/focus_passages.py FORK OLD prepare [--groups 3000]
python scripts/waltzer_assistant/focus_passages.py FORK OLD score CHECKPOINT ...
"""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import batched, combinations
from pathlib import Path
from random import Random

from cf_plan import _checked, _key, completion, lesson, prefix
from focus_panel import held_out
from focus_plan import replay
from foundation_data import _rows
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer
from rollouts import predict
from tool_calling.framing import CONTROL_TOKENS
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

LOCK = 'focus-passages-lock.json'
RULE = 'Give just the answer from the passage, or UNKNOWN if it is missing.'


def _context(text):
    """Treat case and whitespace variants as one passage throughout the study."""
    return sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def _groups(old, split, excluded):
    """Keep one triplet per passage. Reject ambiguous duplicate questions, not just labels."""
    passages = defaultdict(dict)
    for row in _rows(old / 'sources', 'squad_v2', split):
        text = row['context']
        question = row['question'].strip()
        answers = tuple(dict.fromkeys(a.strip() for a in row['answers']['text']))
        questions = passages[text]
        key = question.casefold()
        questions[key] = None if key in questions else (question, answers)

    rng = Random(12626)
    contexts = list(passages)
    rng.shuffle(contexts)
    for text in contexts:
        digest = _context(text)
        if digest in excluded or any(marker in text for marker in CONTROL_TOKENS):
            continue
        spans, missing = [], []
        for item in passages[text].values():
            if not item:
                continue
            q, refs = item
            if not q or any(marker in q for marker in CONTROL_TOKENS):
                continue
            if not refs:
                missing.append((q, ('UNKNOWN',)))
            elif all(0 < len(a) <= 70 and a in text and a.upper() != 'UNKNOWN' for a in refs):
                spans.append(item)
        if not missing or len(spans) < 2:
            continue
        rng.shuffle(spans)
        for (q, answers), (r, others) in combinations(spans, 2):
            left = [a.casefold() for a in answers]
            right = [a.casefold() for a in others]
            if (any(a in b or b in a for a in left for b in right)
                    or any(a in r.casefold() for a in left) or any(b in q.casefold() for b in right)):
                continue
            excluded.add(digest)
            yield text, [(q, answers), (r, others), rng.choice(missing)]
            break


def _cases(text, questions):
    """Keep the original passage out of each second request."""
    return [{'tools': [], 'messages': [{'role': 'user', 'content': f'{text}\n{q}\n{RULE}'}],
             'follow': f'From the same passage: {q}\n{RULE}', 'references': refs}
            for q, refs in questions]


def _branch(first, reply, case):
    """Add one question to a completed exchange, without conditioning on its sibling."""
    return {'tools': [], 'messages': [*first['messages'], reply, {'role': 'user', 'content': case['follow']}]}


def _panel(fork, old):
    """Exclude the entire upstream training split and all passages in either old QA panel."""
    excluded = {_context(row['context']) for row in _rows(old / 'sources', 'squad_v2', 'train')}
    manifest = json.loads((old / 'pool/manifest.json').read_bytes())
    ids = set()
    for part in ('validation', 'confirmation'):
        for task in ('span', 'missing'):
            path = old / 'pool' / f'{part}-{task}.jsonl'
            if _sha256(path) != manifest['pools'][path.name]['sha256']:
                raise ValueError(f'Changed QA pool: {path}')
            with path.open() as stream:
                ids.update(json.loads(line)['execution']['source_id'] for line in stream)
    for row in _rows(old / 'sources', 'squad_v2', 'validation'):
        if row['id'] in ids:
            excluded.add(_context(row['context']))
            ids.remove(row['id'])
    if ids:
        raise ValueError('Old validation questions missing from source')
    path = fork / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(path)
    groups, keys, contexts = [], set(), []
    for text, questions in _groups(old, 'validation', excluded):
        cases = _cases(text, questions)
        prompts = [prefix(tokenizer, case) for case in cases]
        if max(map(len, prompts)) > 384:
            continue
        group_keys = {_key(p).hex() for p in prompts}
        if len(group_keys) != 3 or keys & group_keys:
            raise ValueError('Duplicate passage probe')
        keys.update(group_keys)
        contexts.append(_context(text))
        groups.append(cases)
        if len(groups) == 100:
            break
    if len(groups) < 100:
        raise ValueError(f'Only {len(groups)} clean validation groups')
    digest = sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
    return groups, {'panel': digest, 'tokenizer': _sha256(path), 'contexts': contexts, 'keys': sorted(keys)}


def _paired(tokenizer, text, questions):
    """Match the supervised tokens; only the second and third histories change."""
    cases = _cases(text, questions)
    first = {'role': 'assistant', 'content': questions[0][1][0]}
    pairs = []
    for i, case in enumerate(cases):
        target = {'role': 'assistant', 'content': case['references'][0]}
        output = completion(tokenizer, target)
        _checked(tokenizer, {'tools': [], 'task': 'passage', 'target': target}, output)
        single = prefix(tokenizer, case)
        follow = prefix(tokenizer, _branch(cases[0], first, case)) if i else single
        if max(len(single), len(follow)) + len(output) > 384:
            return []
        pairs.append((lesson(single, output), lesson(follow, output)))
    return pairs


def _unique(rows, seen):
    """Check the prefix of each supervised answer, not masked conversation history."""
    keys = [_key(row['tokens'][:i]) for row in rows for i, active in enumerate(row['loss_mask'])
            if active and not row['loss_mask'][i - 1]]
    if len(set(keys)) != len(keys) or seen.intersection(keys):
        return False
    seen.update(keys)
    return True


def _reviews(fork, tokenizer, held, seen, name):
    """Draw distinct short batches from a previous verified training plan."""
    info = json.loads((fork / f'{name}.json').read_bytes())
    count = sum(c['updates'] for c in info['counts'].values())
    for kind, rows in replay(fork, tokenizer, held, name, 0, count):
        if kind.startswith('review_') or any(len(row['tokens']) > 384 for row in rows):
            continue
        if _unique(rows, seen):
            yield 'review_' + kind, rows
    raise ValueError(f'Insufficient distinct review in {name}')


def prepare(fork, old, count):
    """Write paired plans with three targets per passage and half rehearsal."""
    if count <= 0 or count % 2:
        raise ValueError('Use a positive even group count for complete batches')
    lock = json.loads((fork / LOCK).read_bytes())
    path = fork / 'base/tokenizer.json'
    if _sha256(path) != lock['tokenizer']:
        raise ValueError('Changed tokenizer')
    tokenizer = Tokenizer.load(path)
    held = held_out(fork) | {bytes.fromhex(key) for key in lock['keys']}
    seen = held.copy()
    examples = []
    for text, questions in _groups(old, 'train', set(lock['contexts'])):
        pairs = _paired(tokenizer, text, questions)
        # The first question is intentionally identical in both arms.
        if pairs and _unique([pairs[0][0], *pairs[1], *pairs[2]], seen):
            examples.extend(pairs)
            if len(examples) == count * 3:
                break
    if len(examples) != count * 3:
        raise ValueError(f'Only {len(examples) // 3} usable groups; reduce --groups')
    rng = Random(12627)
    rng.shuffle(examples)
    sources = [_reviews(fork, tokenizer, held, seen, name)
               for name in ('focus-teacher', 'route-shuffle', 'broad-direct')]
    with ExitStack() as stack:
        arms = [Plan(fork, 'focus-passage-' + name, stack) for name in ('single', 'follow')]
        for i, batch in enumerate(batched(examples, BATCH, strict=True)):
            kind, review = next(sources[(0, 1, 0, 2)[i % 4]])
            for arm, rows in zip(arms, zip(*batch, strict=True), strict=True):
                arm.add('passage', rows, shared=False)
                arm.add(kind, review)
        if arms[0].targets.digest() != arms[1].targets.digest():
            raise ValueError('Different target order')
        for arm in arms:
            arm.finish()


def _row(index, case, turn):
    """Accept any literal annotated response; a skipped follow-up is still a miss."""
    refs = case['references']
    text = turn.response.get('content') if turn else None
    valid = bool(text and text.strip())
    return {'group': index, 'targets': refs, 'reply': text, 'invalid': not valid,
            'ok': valid and text in refs, 'missing': refs == ('UNKNOWN',),
            'false_unknown': text == 'UNKNOWN' and 'UNKNOWN' not in refs}


def _summary(rows):
    """Distinguish correct abstention from ignoring answerable questions."""
    return {'n': len(rows), 'ok': sum(r['ok'] for r in rows), 'invalid': sum(r['invalid'] for r in rows),
            'false_unknown': sum(r['false_unknown'] for r in rows), 'missing': sum(r['missing'] for r in rows),
            'abstained_correctly': sum(r['missing'] and r['ok'] for r in rows)}


def score(fork, checkpoint, groups, digest):
    """Feed back the model's public reply, including wrong answers, never the reference."""
    name = f'{checkpoint.parent.name}-{checkpoint.stem}'
    dest = fork / 'reports' / f'focus-passages-{name}.json'
    if checkpoint.name == 'latest.pt' or dest.exists():
        raise ValueError(f'Use a new immutable checkpoint: {dest}')
    if checkpoint.parents[1].resolve() != fork.resolve():
        raise ValueError('Use a checkpoint from the reserved tokenizer fork')
    model, tokenizer = load_assistant(fork, checkpoint)
    prompts = [case for group in groups for case in group]
    direct = [_row(i // 3, case, turn) for i, (case, turn) in enumerate(
        zip(prompts, predict(model, tokenizer, prompts), strict=True))]
    branches = []
    for i, group in enumerate(groups):
        first = direct[3 * i]
        if not first['invalid']:
            reply = {'role': 'assistant', 'content': first['reply']}
            branches.extend(_branch(group[0], reply, case) for case in group[1:])
    turns = iter(predict(model, tokenizer, branches))
    follow = []
    total = {'groups': len(groups), 'direct_complete': 0, 'follow_complete': 0, 'all_correct': 0}
    for i, group in enumerate(groups):
        fresh = direct[3 * i:3 * i + 3]
        replies = [_row(i, case, None if fresh[0]['invalid'] else next(turns)) for case in group[1:]]
        follow.extend(replies)
        direct_ok = all(r['ok'] for r in fresh)
        dialogue_ok = fresh[0]['ok'] and all(r['ok'] for r in replies)
        total['direct_complete'] += direct_ok
        total['follow_complete'] += dialogue_ok
        total['all_correct'] += direct_ok and dialogue_ok
    total.update(direct=_summary(direct), matched_direct=_summary([r for i, r in enumerate(direct) if i % 3]),
                 follow=_summary(follow))
    dest.parent.mkdir(exist_ok=True)
    with dest.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'panel': digest, 'total': total,
                   'direct': direct, 'follow': follow}, stream)
    print('PASSAGES', name, total, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fork', type=Path)
    parser.add_argument('old', type=Path)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('reserve')
    actions.add_parser('prepare').add_argument('--groups', type=int, default=3000)
    actions.add_parser('score').add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.fork, args.old, args.groups)
    else:
        panel, reservation = _panel(args.fork, args.old)
        lock_path = args.fork / LOCK
        if args.action == 'reserve':
            with lock_path.open('x') as out:
                json.dump(reservation, out)
            print('PASSAGES', len(panel), reservation['panel'])
        elif json.loads(lock_path.read_bytes()) != reservation:
            raise ValueError('Changed passage panel')
        else:
            for path in args.checkpoints:
                score(args.fork, path, panel, reservation['panel'])
