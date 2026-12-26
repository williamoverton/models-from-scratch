"""Separate serialization errors from wrong tool decisions for a spaced assistant.

uv run --locked python scripts/waltzer_assistant/quoted_arguments.py "$checkpoint"
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from assistant_panels import v3_cases
from external_transfer import menus
from score_assistant import answers, call_scores
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

_QUOTE = re.compile(r'''(?<!\w)["'“‘`]''')


def align(text):
    """Give a quote after a word boundary a separator, leaving apostrophes inside words alone."""
    return _QUOTE.sub(r'\g<0> ', text)


def quote_case(case):
    """Change only the user input. No knowledge of gold tools or fields is needed."""
    messages = [{**m, 'content': align(m['content'])} if m['role'] == 'user' else m for m in case['messages']]
    return {**case, 'messages': messages}


def _score(model, tokenizer, pairs):
    """Evaluate only changed prefixes. Both branches must generate exactly the same argument tokens."""
    ids, raw, padded = [], [], []
    for i, case in pairs:
        baseline = spaced_case(case)
        shifted = quote_case(baseline)
        if shifted == baseline:
            continue
        ids.append(i)
        raw.append(baseline)
        padded.append(shifted)
    plain = call_scores(model, tokenizer, raw)
    aligned = call_scores(model, tokenizer, padded)
    return [{'index': i, 'before': a, 'after': b} for i, a, b in zip(ids, plain, aligned, strict=True)]


def _api(model, tokenizer, lab):
    """Also score the untouched prompt against bare one-field output, separately from the real contract."""
    cases = list(menus(lab))
    rows = _score(model, tokenizer, ((i, x) for i, (x, _) in enumerate(cases)))
    bare, singles, flipped, without = [], [], [], []
    for row in rows:
        case, negative = cases[row['index']]
        request = quote_case(spaced_case(case))
        flipped.append({**request, 'tools': request['tools'][::-1]})
        without.append(quote_case(spaced_case(negative)))
        if len(case['messages'][1]['tool_call']['arguments']) == 1:
            singles.append(row)
            bare.append({**case, 'messages': [spaced_case(case)['messages'][0], case['messages'][1]]})
    for row, actual in zip(singles, call_scores(model, tokenizer, bare), strict=True):
        row['bare_output'] = actual['call_exact']
    reverse = call_scores(model, tokenizer, flipped)
    missing = answers(model, tokenizer, without, budget=1)
    for row, other, omitted in zip(rows, reverse, missing, strict=True):
        row['both'] = row['after']['call_exact'] and other['call_exact']
        row['false_call'] = omitted['called']
    return rows


@torch.inference_mode()
def run(checkpoint):
    """Record paired decisions and count gains and regressions on changed requests."""
    path = checkpoint.with_name(f'quotes-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    lab = checkpoint.parent.parent
    model, tokenizer = load_assistant(lab, checkpoint)
    with autocast():
        results = {'api': _api(model, tokenizer, lab), 'v3': _score(
            model, tokenizer, ((i, c) for group, i, c in v3_cases() if group == 'v3'))}
    with path.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), **results}, stream)
    for name, rows in results.items():
        changes = defaultdict(Counter)
        for row in rows:
            for metric in ('name_exact', 'arguments_given_name', 'call_exact'):
                changes[metric][row['before'][metric], row['after'][metric]] += 1
        print('QUOTES', path, name, len(rows), dict(changes), 'bare output', sum(r.get('bare_output', 0) for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    run(parser.parse_args().checkpoint)
