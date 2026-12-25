"""Does needing the previous user turn improve actual use of it?

uv run --locked python scripts/waltzer_assistant/conversation_plan.py "$lab"
"""

import argparse
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random

from availability_pairs import _FILTER, _terms, single_requests
from conversation_lessons import group
from lesson_plan import BATCH, Plan, encode, original_calls
from model_tokenizer import Tokenizer
from priority_plan import _replay
from word_boundaries import spaced_row


def _requests(lab, tokenizer, count):
    """Choose distinct training queries with an explicit removable identifier and another literal argument."""
    chosen, seen = [], set()
    rows = original_calls(lab, 245000, 156844)
    for text, tool, values in single_requests(tokenizer, rows):
        key = text.casefold().strip()
        if key in seen or len(values) < 2 or not tool['name'].startswith(('read_', 'list_', 'find_', 'get_', 'lookup_', 'fetch_')):
            continue
        if len(text) > 230 or _FILTER.search(text + ' ' + tool['description'] + ' ' + tool['name']):
            continue
        if any(len(v) < 2 or text.count(v) != 1 or any(v in other for other in values if other != v) for v in values):
            continue
        if not all(re.fullmatch(r'[a-z]+(?:_[a-z]+){0,3}', k) for k in tool['parameters']):
            continue
        eligible = [i for i, v in enumerate(values) if re.fullmatch(r'(?=.*\d)[A-Za-z0-9_-]{3,25}', v)
                    and re.search(r'(?<!\w)' + re.escape(v) + r'(?!\w)', text)]
        if not eligible:
            continue
        seen.add(key)
        chosen.append((text, tool, values, eligible))
        if len(chosen) == count:
            return chosen
    raise ValueError(f'Not enough literal requests ({len(chosen)}/{count})')


def _history(pool, index, rng):
    """Require a value from a previous turn or the latest one. Never invent a follow-up result."""
    text, target, values, eligible = pool[index]
    i = rng.choice(eligible)
    key = target['parameters'][i].replace('_', ' ')
    value = values[i]
    partial = text.replace(value, 'that ' + key)
    menu, labels = [target], _terms(pool[index][:3])
    for candidate in rng.sample(pool, 64):
        other = candidate[1]
        if any(t['name'] == other['name'] for t in menu) or not labels.isdisjoint(_terms(candidate[:3])):
            continue
        menu.append(other)
        if len(menu) == 3:
            break
    rng.shuffle(menu)
    action = {'role': 'assistant', 'tool_call': {'name': target['name'], 'arguments': values}}
    question = rng.choice(('Which {}?', 'What {} should I use?', 'Which {} do you mean?')).format(key)
    short = rng.choice(('{}', 'It is {}.', '{}, please.', 'Use {}.')).format(value)
    note = rng.choice(('My {} is {}.', 'The {} for this request is {}.', 'Remember this {}: {}.')).format(key, value)

    def framed(prompt, answer, reply):
        """The only varying part is the last user turn."""
        return {'tools': menu, 'messages': [{'role': 'user', 'content': prompt},
                                            {'role': 'assistant', 'content': answer},
                                            {'role': 'user', 'content': reply}, action]}

    for prompt, answer, reply in ((partial, question, short), (note, 'Understood.', partial)):
        yield framed(prompt, answer, text), framed(prompt, answer, reply)


def _call(tokenizer, source, stats):
    """Supervise the proposed call only, not the supplied assistant history or a fictitious EOD."""
    row = encode(tokenizer, source)
    start = row['tokens'].index(tokenizer.control_token_ids['<TOOL_CALL>'])
    row['loss_mask'][:start] = [False] * start
    row['tokens'].pop()
    row['loss_mask'].pop()
    return spaced_row(tokenizer, 'history', row, stats)


def prepare(lab):
    """Hold the actual actions and ordinary task replay fixed across 10K steps in both arms."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    pool = _requests(lab, tokenizer, 3600)
    print('HISTORY', len(pool), len({x[1]['name'] for x in pool}), Counter(len(x[2]) for x in pool), flush=True)
    rng = Random(712026)
    replay = {
        'action': _replay(lab, 'ordinary-words', {'v3', 'bind'}),
        'control': _replay(lab, 'uniform-words', {'new_fields', 'removal', 'literal', 'composed', 'public'}),
        'reason': _replay(lab, 'assisted-words', {'digits', 'calculator', 'quartz', 'ropes', 'equation'}),
        'language': _replay(lab, 'uniform-words', {'chat', 'ground', 'bool', 'sentiment', 'entailment',
                                                  'state', 'tracking', 'dialogue', 'logic', 'quantity'}),
        'choices': _replay(lab, 'ordinary-words', {'story', 'common'}),
    }
    stats, episode, slot = Counter(), 0, 0
    with ExitStack() as stack:
        repeat = Plan(lab, 'restated-words', stack)
        split = Plan(lab, 'followup-words', stack)
        for _ in range(100):
            order = (['episode'] * 20 + ['history'] * 12 + ['action'] * 23 + ['control'] * 14 +
                     ['language'] * 12 + ['reason'] * 12 + ['choices'] * 7)
            rng.shuffle(order)
            for name in order:
                if name in replay:
                    family, batch = next(replay[name])
                    repeat.add(family, batch)
                    split.add(family, batch)
                    continue
                if name == 'episode':
                    shared, long, short = group(episode)
                    episode += 1
                    pairs = [(x, x) for x in shared] + [(long, short)]
                    rng.shuffle(pairs)
                    for k, plan in enumerate((repeat, split)):
                        rows = [spaced_row(tokenizer, name, encode(tokenizer, p[k]), stats) for p in pairs]
                        plan.add(name, rows, shared=False)
                else:
                    pairs = [p for i in range(slot, slot + BATCH // 2) for p in _history(pool, i, rng)]
                    slot += BATCH // 2
                    for k, plan in enumerate((repeat, split)):
                        plan.add(name, [_call(tokenizer, pair[k], stats) for pair in pairs], shared=False)
        if repeat.targets.digest() != split.targets.digest() or repeat.shared.digest() != split.shared.digest():
            raise ValueError('Mismatched supervision or replay')
        repeat.finish()
        split.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
