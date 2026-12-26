"""Mix training-only reading and short natural requests with derived decision problems."""

import json
from itertools import chain, count
from random import Random

import distill_lessons
import distill_seeds
from tool_calling.prepare_data import _sha256

POOLS = ('span', 'missing', 'yes', 'no', 'chat', 'format')
GENERATORS = (distill_lessons.ranking, distill_lessons.exchange, distill_lessons.selection,
              distill_lessons.rules, distill_lessons.revision)


def _requests(pool, path, rng):
    """Read each line once, keeping the supplied answer separate from the user's request."""
    with path.open('rb') as stream:
        lines = enumerate(stream, 1)
        if pool in ('chat', 'format'):
            # Reuse the text-only, no-persona filters from offline scoring.
            while True:
                key, messages, answer, _, source = distill_seeds.natural(pool, {pool: lines}, rng)
                if len(messages) == 1:
                    yield {'id': key, 'family': source,
                           'turns': [{'user': messages[0]['content'], 'answer': answer, 'checked': False}]}
        else:
            for i, line in lines:
                record = json.loads(line)
                user, response = record['messages']
                question, answer = user['content'], response['content']
                if (record['tools'] or user['role'] != 'user' or response['role'] != 'assistant'
                        or distill_seeds.UNSAFE.search(question) or distill_seeds.UNSAFE.search(answer)):
                    continue
                if pool == 'span':
                    if answer not in question.rsplit('\n', 2)[0]:
                        continue
                elif answer != {'yes': 'YES', 'no': 'NO', 'missing': 'UNKNOWN'}[pool]:
                    raise ValueError(f'Unexpected answer in {pool}:{i}')
                if pool in ('span', 'missing'):
                    # The supplied span is a possible answer, not necessarily the shortest one.
                    question = question.replace('Copy the shortest answer from the text.',
                                                'Copy the answer from the text.')
                yield {'id': f'{pool}:{i}', 'family': pool,
                       'turns': [{'user': question, 'answer': answer, 'checked': pool != 'span'}]}


def _reading(streams):
    """Ask two real questions about one passage. Only the opening can also get standalone practice."""
    items = list(chain(streams['span'], streams['missing']))
    rng = Random(26035)
    rng.shuffle(items)
    opening, followups = {}, []
    singles = {'span': [], 'missing': []}
    for item in items:
        turn = item['turns'][0]
        passage, question, instruction = turn['user'].rsplit('\n', 2)
        previous = opening.get(passage)
        if previous:
            first = previous['turns'][0]
            if (first['user'].rsplit('\n', 2)[1] != question
                    and first['answer'].casefold() != turn['answer'].casefold()):
                # Require a change of answer. Never teach two consecutive UNKNOWN replies.
                followups.append({'id': f"{previous['id']}+{item['id']}", 'family': 'reading',
                                  'turns': [first, {**turn, 'user': f'{question}\n{instruction}'}]})
                opening.pop(passage)
                continue
        singles[item['family']].append(item)
        opening[passage] = item
    rng.shuffle(followups)
    streams['reading'] = iter(followups)
    for name, rows in singles.items():
        streams[name] = iter(rows)


def _reasoning(make):
    """Reuse verified scene generators only where the answer follows from user messages alone."""
    name = make.__name__
    for i in count():
        messages, answer, _ = make(Random(f'live:{name}:{i}'))
        # The opening can ask for prose even when the last turn demands an exact price.
        turns = [{'user': user['content'], 'answer': reply['content'], 'checked': make == distill_lessons.exchange}
                 for user, reply in zip(messages[:-1:2], messages[1::2], strict=True)]
        checked = make != distill_lessons.revision and ' ' not in answer
        turns.append({'user': messages[-1]['content'], 'answer': answer, 'checked': checked})
        yield {'id': f'{name}:{i}', 'family': name, 'turns': turns}


def sources(pool):
    """Verify upstream selections and return independent without-replacement exercise streams."""
    manifest = json.loads((pool / 'manifest.json').read_bytes())
    digests, streams = {}, {}
    for name in POOLS:
        path = pool / f'train-{name}.jsonl'
        digest = _sha256(path)
        if digest != manifest['pools'][path.name]['sha256']:
            raise ValueError(f'Changed training pool: {path}')
        digests[path.name] = digest
        streams[name] = _requests(name, path, Random('natural:' + name))
    _reading(streams)
    for make in GENERATORS:
        streams[make.__name__] = _reasoning(make)
    return streams, {'manifest': _sha256(pool / 'manifest.json'), 'files': digests}


def schedule():
    """Draw one varied task per update. Balance binary labels and retain answerable passages."""
    rng = Random(261226)
    for block in count():
        order = (['span'] * 4 + ['missing'] * 2 + ['reading', 'yes', 'no', 'format' if block % 5 == 4 else 'chat']
                 + ['ranking', 'exchange', 'selection', 'rules'] * 3 + ['revision'] * 2)
        rng.shuffle(order)
        yield from order
