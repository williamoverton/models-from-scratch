"""One-shot v3 assessment on question texts not used for checkpoint selection.

uv run --locked python scripts/waltzer_assistant/remaining_calls.py "$checkpoint"
No execution: compare the proposal, then replay the recorded result in its correct history.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from assistant_panels import BUNDLE, NUMBER, _evenly_spaced, v3_cases
from score_assistant import answers, autocast, call_scores
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def remaining():
    """Exclude even differently ordered menus when the normalized request has appeared before."""
    seen = {index for _, index, _ in v3_cases()}
    with (BUNDLE / 'structured/validation.jsonl').open() as stream:
        cases = list(map(json.loads, stream))
    schemas = defaultdict(list)
    for index, case in enumerate(cases):
        schemas[case['execution']['schema_id']].append(index)
    for indices in schemas.values():
        seen.update(_evenly_spaced(indices, 5))
    questions = [' '.join(c['messages'][0]['content'].casefold().split()) for c in cases]
    used = {questions[i] for i in seen}
    for index, question in enumerate(questions):
        if question not in used:
            used.add(question)
            yield index, spaced_case(cases[index])


def score(model, tokenizer, cases):
    """Score every action. Score answer value only if a single number is the unambiguous reference."""
    reverse = {i: {**c, 'tools': c['tools'][::-1]} for i, c in cases.items() if len(c['tools']) > 1}
    calls = call_scores(model, tokenizer, cases.values())
    flipped = dict(zip(reverse, call_scores(model, tokenizer, reverse.values()), strict=True))
    prompts = {}
    for i, c in cases.items():
        result, response = c['messages'][2:]
        value = result['content']
        if NUMBER.fullmatch(value) and NUMBER.findall(response['content']) == [value]:
            prompts[i] = {**c, 'messages': c['messages'][:3]}
    replies = dict(zip(prompts, answers(model, tokenizer, prompts.values()), strict=True))
    for (i, case), proposal in zip(cases.items(), calls, strict=True):
        row = {'index': i, 'schema': case['execution']['schema_id'], 'tools': len(case['tools']),
               'arity': len(case['messages'][1]['tool_call']['arguments']), **proposal}
        if i in flipped:
            row['reverse'] = flipped[i]['call_exact']
            row['both'] = row['call_exact'] and row['reverse']
        if i in replies:
            reply = replies[i]
            expected = case['messages'][2]['content']
            row['value'] = reply['stop'] and NUMBER.findall(reply['text']) == [expected]
            row['complete'] = row['value'] and row['call_exact']
        yield row


@torch.inference_mode()
def evaluate(checkpoint):
    """Save one result per question, under the selected checkpoint only."""
    output = checkpoint.with_name(f'remaining-{checkpoint.stem}.json')
    if output.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable snapshot')
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    with autocast():
        rows = list(score(model, tokenizer, dict(remaining())))
    with output.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'rows': rows}, stream)
    counts = Counter(k for row in rows for k, v in row.items() if v is True)
    print('REMAINING', output, len(rows), counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    evaluate(parser.parse_args().checkpoint)
