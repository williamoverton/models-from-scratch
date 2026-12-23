"""Hold the observed weather, station and tool catalog fixed while varying the question.

lab=trained-models/waltzer-rd-20261218
uv run --locked python scripts/waltzer_assistant/rephrase.py "$lab/read-base-s42-b3/snapshot-76000.pt" "$lab/assistant-32k" "$lab/adapt-read-base-76000"
"""

import argparse
import json
from pathlib import Path

import torch

from adapt import load_assistant
from assess import evaluate
from shared._checkpoint_io import lock_run
from tool_calling.batching import Record
from tool_calling.framing import format_record
from tool_calling.prepare_data import _sha256


QUESTIONS = {
    'first': '{station}: current {reading}, please.',
    'leading_space': ' {station}: current {reading}, please.',
    'at_first': 'At {station}: current {reading}, please.',
    'at_end': 'Can you look up the {reading} at {station}?',
    'for_end': 'Can you look up the {reading} for {station}?',
}


def rephrase(case, template):
    """Replace only the first user turn, not the call, result or response."""
    station = case['execution']['pair_id'].split(':', 1)[1]
    messages = case['messages']
    reading = messages[2]['content'].split(':', 1)[0]
    question = template.format(station=station, reading=reading)
    return {**case, 'messages': [{**messages[0], 'content': question}, *messages[1:]]}


def encode(case, tokenizer):
    """Use the same assistant-only masking and control tokens as adaptation."""
    framed = format_record(tokenizer, case)
    return Record(torch.tensor(framed['tokens']), torch.tensor(framed['loss_mask']), case['execution']['schema_id'])


def run(snapshot: Path, data: Path, adapted: Path):
    """Assess an isolated assistant on all development wordings, never confirmation."""
    model, tokenizer, splits, step, _ = load_assistant(snapshot, data, adapted)
    path = data / 'structured/validation.jsonl'
    if _sha256(path) != splits['validation']['structured_sha256']:
        raise ValueError('Development split changed')
    cases = [row for row in map(json.loads, path.read_text().splitlines()) if row['execution']['schema_id'] == 'probe/tool']
    results = {}
    for key, template in QUESTIONS.items():
        variant = [rephrase(case, template) for case in cases]
        records = [encode(case, tokenizer) for case in variant]
        if max(len(record.tokens) for record in records) > model.embeddings.context_length + 1:
            raise ValueError('Question exceeds context length')
        scores = evaluate(model, tokenizer, records, variant, generate=True)
        results[key] = scores
        metrics = scores['summary']['probe/tool']
        print(key, {k: metrics[k] for k in ('name_exact', 'arguments_given_name', 'call_exact', 'grounded', 'end_to_end')})
    with (adapted / f'rephrase-{step}.json').open('x') as output:
        json.dump(results, output, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('adapted', type=Path)
    args = parser.parse_args()
    with lock_run(args.adapted):
        run(args.snapshot, args.data_dir, args.adapted)
