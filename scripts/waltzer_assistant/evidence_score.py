"""Measure sensitivity to both the question and the background in paired qualitative reasoning.

uv run --locked python scripts/waltzer_assistant/evidence_score.py "$checkpoint"
"""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from qualitative_pairs import quartz, ropes
from score_assistant import _words, answers
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _decisions(model, tokenizer, pairs):
    """For each question drop only the paragraph, retaining the situation or choices."""
    histories, targets = [], []
    for pair in pairs:
        for case in pair:
            request, answer = case['messages']
            question = request['content']
            targets.append(answer['content'])
            for text in (question, question.split('\n\n', 1)[1]):
                histories.append(spaced_case({'tools': [], 'messages': [{'role': 'user', 'content': text}]}))
    guesses = answers(model, tokenizer, histories, budget=24)
    for responses, expected in zip(batched(guesses, 4, strict=True), batched(targets, 2, strict=True), strict=True):
        actual = [x['text'] for x in responses]
        correct = [r['stop'] and _words(r['text']) == _words(expected[i // 2]) for i, r in enumerate(responses)]
        yield {'references': expected, 'outputs': actual, 'ok': correct[::2], 'without': correct[1::2],
               'both': all(correct[::2]), 'without_both': all(correct[1::2]),
               'distinct': _words(actual[0]) != _words(actual[2])}


@torch.inference_mode()
def run(checkpoint):
    """Score only the validation splits; no adaptation to each individual question."""
    path = checkpoint.with_name(f'evidence-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    lab = checkpoint.parent.parent
    model, tokenizer = load_assistant(lab, checkpoint)
    report = {'sha256': _sha256(checkpoint)}
    with autocast():
        for name, source in [('quartz', quartz), ('ropes', ropes)]:
            rows = list(_decisions(model, tokenizer, source(lab / 'external', 'validation')))
            report[name] = rows
            counts = Counter(k for row in rows for k, v in row.items() if v is True)
            print(name, len(rows), dict(counts), 'individuals', sum(sum(r['ok']) for r in rows))
    with path.open('x') as stream:
        json.dump(report, stream)
    print('EVIDENCE', path, _sha256(path)[:12])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    run(parser.parse_args().checkpoint)
