"""Final-only checks on the selected checkpoint. No live tools or constrained answer vocabulary.

uv run --locked python scripts/waltzer_assistant/confirmation.py "$checkpoint"
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from itertools import batched
from pathlib import Path

import torch
from basic import PROBE_DATA, normalized, short_dialogues
from field_assessment import cases
from foundation_data import turns
from reply import reply
from score_assistant import answers
from shared.precision import autocast
from simple_cases import amazon_reviews
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

FIELD = '7030060ac3be0e4f646e30daf7bff03c7e77c58d48874edb28093962cd46c7bc'


def _field(model, tokenizer):
    """Require exact tool proposals before revealing results; dialogue history is supplied here."""
    panel = cases()
    if sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest() != FIELD:
        raise ValueError('Field panel changed')
    for index, case in enumerate(panel):
        messages = case['messages']
        expected = messages[1].get('tool_call')
        history = messages[:1] if expected else messages[:-1]
        request = {'tools': case['tools'], 'messages': history}
        first = reply(model, tokenizer, request, spaced=True, limit=60)
        if expected:
            correct = first.get('tool_call') == expected
            actual = {}
            if correct:
                history.extend([first, messages[2]])
                actual = reply(model, tokenizer, request, spaced=True, limit=60)
        else:
            correct = 'content' in first
            actual = first
        solved = correct and 'content' in actual and actual['content'].strip() == messages[-1]['content'].strip()
        yield {'pair': index // 2, 'family': case['family'], 'action': correct, 'first': first,
               'reply': actual, 'ok': solved}


def _amazon(model, tokenizer):
    """Demand the literal label and a clean stop under both orderings, not just valid syntax."""
    data = list(amazon_reviews(PROBE_DATA / 'sentiment-uci.zip'))
    histories, targets = [], []
    for example in data:
        prompt, answer = example['turns'][-1]
        targets.append(answer.removesuffix('.').upper())
        for order in ('"YES"/"NO"', '"NO"/"YES"'):
            question = f'{prompt} Answer with either {order} only.'
            histories.append(spaced_case({'tools': [], 'messages': [{'role': 'user', 'content': question}]}))
    guesses = answers(model, tokenizer, histories, budget=12)
    for target, pair in zip(targets, batched(guesses, 2, strict=True), strict=True):
        ok = [v['stop'] and v['text'] == target for v in pair]
        yield {'answer': target, 'replies': pair, 'first': ok[0], 'second': ok[1], 'both': all(ok)}


def _dialogue(model, tokenizer):
    """Use the assistant's own first reply even when wrong. Never supply a gold first answer."""
    data = list(short_dialogues(tokenizer))
    dialogs = [spaced_case(turns(row['kind'], row['turns'])) for row in data]
    first = answers(model, tokenizer, [{**c, 'messages': c['messages'][:1]} for c in dialogs], budget=40)
    for case, guess in zip(dialogs, first, strict=True):
        case['messages'][1]['content'] = guess['text']
        case['messages'].pop()
    second = answers(model, tokenizer, dialogs, budget=40)
    for row, x, y in zip(data, first, second, strict=True):
        a, b = [v['stop'] and normalized(v['text']) == normalized(gold)
                for v, (_, gold) in zip((x, y), row['turns'], strict=True)]
        yield {'kind': row['kind'], 'pair': row['pair'], 'replies': [x, y], 'first': a, 'second': b, 'both': a and b}


@torch.inference_mode()
def run(checkpoint):
    """Persist each outcome without republishing external stories or review texts."""
    path = checkpoint.with_name(f'independent-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    model, tokenizer = load_assistant(checkpoint.parent.parent, checkpoint)
    fields = list(_field(model, tokenizer))
    with autocast():
        reviews = list(_amazon(model, tokenizer))
        dialogue = list(_dialogue(model, tokenizer))
    groups = defaultdict(list)
    for r in fields:
        groups[r['family']].append(r['ok'])
    for name, values in groups.items():
        print(name, sum(values), '/', len(values), 'pairs', sum(map(all, batched(values, 2, strict=True))))
    for kind in ('story', 'spans', 'none', 'reviews'):
        rows = reviews if kind == 'reviews' else [r for r in dialogue if r['kind'] == kind]
        print(kind, len(rows), {k: sum(r[k] for r in rows) for k in ('first', 'second', 'both')})
    with path.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'panel': FIELD, 'field': fields,
                   'reviews': reviews, 'dialogues': dialogue}, stream)
    print('CONFIRMATION', path, _sha256(path)[:12])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    run(parser.parse_args().checkpoint)
