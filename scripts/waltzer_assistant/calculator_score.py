"""Can a calculator help when Waltzer must choose the operation and supply both arguments?

uv run --locked python scripts/waltzer_assistant/calculator_score.py "$checkpoint"
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

import torch
from foundation_data import _rows
from score_assistant import answers, call_scores
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

_TOOLS = {
    '+': ('sum_entries', ['first', 'second'], 'Add the two values together.'),
    '-': ('take_away', ['starting_value', 'decrease'], 'Subtract the decrease from the starting value.'),
    '*': ('product_of_values', ['factor', 'multiplier'], 'Multiply the factor by the multiplier.'),
    '/': ('split_evenly', ['total', 'groups'], 'Divide the total by the number of equal groups.'),
}
_ALIASES = ('vale', 'shoal', 'birch', 'copper')
_STEP = re.compile(r'\s*\(\s*(\d+)(?:\.0)?\s*([-+*/])\s*(\d+)(?:\.0)?\s*\)\s*')


def subset(lab, final):
    """Select verifiable single operations where both operands are written in the request."""
    for row in _rows(lab / 'external', 'svamp', 'test' if final else 'train'):
        m = _STEP.fullmatch(row['Equation'])
        if not m:
            continue
        left, op, right = m.groups()
        a, b, result = int(left), int(right), int(row['Answer'])
        if not {'+': a + b == result, '-': a - b == result, '*': a * b == result,
                '/': b != 0 and b * result == a}[op]:
            continue
        text = row['Body'] + ' ' + row['Question']
        numbers = re.findall(r'\b\d+\b', text)
        if Counter((left, right)) <= Counter(numbers):
            yield row['ID'], text, op, [left, right], row['Answer'], len(numbers)


def catalog(example, opaque):
    """Randomize positions per request, independently of the operator. No result in the input."""
    uid, text, target, values, result, _ = example
    rng = Random(f'arithmetic-menu:{uid}')
    aliases = rng.sample(_ALIASES, 4)
    menu = []
    for alias, (op, (name, fields, desc)) in zip(aliases, _TOOLS.items(), strict=True):
        if opaque:
            name = alias
        menu.append({'name': name, 'parameters': fields, 'description': desc})
        if op == target:
            request = {'name': name, 'arguments': values}
    rng.shuffle(menu)
    prompt = f'Use one of the available tools. {text} Give just the number.'
    return spaced_case({'tools': menu, 'messages': [
        {'role': 'user', 'content': prompt}, {'role': 'assistant', 'tool_call': request},
        {'role': 'tool', 'content': result}]})


def _calls(model, tokenizer, data, cases):
    """Credit either order for commutative operations, never for subtraction or division."""
    scores = call_scores(model, tokenizer, cases)
    both_orders = []
    for i, (example, case) in enumerate(zip(data, cases, strict=True)):
        messages = case['messages']
        call = messages[1]['tool_call']
        if example[2] not in ('+', '*') or example[3][0] == example[3][1]:
            continue
        swapped = {**call, 'arguments': call['arguments'][::-1]}
        history = [messages[0], {'role': 'assistant', 'tool_call': swapped}, messages[2]]
        both_orders.append((i, {**case, 'messages': history}))
    swapped = call_scores(model, tokenizer, [x for _, x in both_orders])
    for (i, case), score in zip(both_orders, swapped, strict=True):
        if score['call_exact']:
            cases[i] = case
            scores[i] = score
        elif score.get('arguments_given_name', False):
            scores[i]['arguments_given_name'] = True
    return scores


def _panel(model, tokenizer, data, opaque):
    """Only correct proposals receive an observation. Require clean stopping and an exact answer."""
    cases = [catalog(x, opaque) for x in data]
    original = _calls(model, tokenizer, data, cases)
    reverse = _calls(model, tokenizer, data, [{**c, 'tools': c['tools'][::-1]} for c in cases])
    right = [i for i, row in enumerate(original) if row['call_exact']]
    replies = answers(model, tokenizer, [cases[i] for i in right], budget=12)
    ended = {i for i, r in zip(right, replies, strict=True) if r['stop'] and r['text'].strip() == data[i][4]}
    for i, (row, other) in enumerate(zip(original, reverse, strict=True)):
        uid, _, op, _, _, count = data[i]
        yield {'id': uid, 'operator': op, 'numbers': count, **row,
               'stable': row['call_exact'] and other['call_exact'], 'solved': i in ended}


@torch.inference_mode()
def evaluate(checkpoint, final):
    """Report name choice, argument quality, stability and gated completion separately."""
    kind = 'calculator-final' if final else 'calculator'
    path = checkpoint.with_name(f'{kind}-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    lab = checkpoint.parent.parent
    model, tokenizer = load_assistant(lab, checkpoint)
    data = list(subset(lab, final))
    report = {'sha256': _sha256(checkpoint), 'final': final}
    with autocast():
        for name, opaque in [('named', False), ('opaque', True)]:
            rows = list(_panel(model, tokenizer, data, opaque))
            report[name] = rows
            print(name, len(rows), dict(Counter(k for row in rows for k, v in row.items() if v is True)))
    with path.open('x') as stream:
        json.dump(report, stream)
    print('CALCULATOR', path, _sha256(path)[:12], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.final)
