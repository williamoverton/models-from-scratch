"""Score known weather tools and rarely seen declarations without executing a call.

lab=trained-models/waltzer-rd-20261218
uv run --locked python scripts/waltzer_assistant/toolbox.py "$lab/read-base-s42-b3/snapshot-76000.pt" "$lab/assistant-32k" "$lab/adapt-read-base-76000"
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from adapt import load_assistant
from assess import evaluate
from familiar_tools import familiar_tools
from rephrase import encode
from routing import evaluate_catalogs
from shared._checkpoint_io import lock_run
from weather_tools import fixed_weather


def score(model, tokenizer, cases, *, results=False):
    """Keep the prompt and unrestricted prediction distinct from a forced legal name."""
    records = [encode(case, tokenizer) for case in cases]
    if max(len(record.tokens) for record in records) > model.embeddings.context_length + 1:
        raise ValueError('Toolbox interaction exceeds the model context')
    report = evaluate(model, tokenizer, records, cases, generate=results)
    report['cases_sha256'] = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    for row, case in zip(report['rows'], cases, strict=True):
        row.update(case['execution'])
    return report


def score_orders(model, tokenizer, cases, rows):
    """Score both catalog orders from one copy of each request, without supplying a value."""
    # Each adjacent pair uses the same request and reverses all four definitions.
    for first, second in zip(cases[::2], cases[1::2], strict=True):
        if first['messages'] != second['messages'] or first['tools'] != second['tools'][::-1]:
            raise ValueError('Catalog orders do not contain the same task')
    for choice in evaluate_catalogs(model, tokenizer, cases[::2]):
        for offset, order in enumerate(('original', 'reversed')):
            row = rows[2 * choice['index'] + offset]
            row['legal_name'] = choice[order][0] > 0
            row['legal_call'] = row['legal_name'] and row['arguments_given_name']


def run(snapshot: Path, data: Path, adapted: Path, split: str):
    """Use the exact saved assistant; never train on the diagnostic requests."""
    model, tokenizer, _, step, cursor = load_assistant(snapshot, data, adapted)
    if not (adapted / f'{split}-{step}.json').is_file():
        raise ValueError(f'Run the {split} evaluation for this endpoint first')
    destination = adapted / f'toolbox-{split}-{step}.json'
    if destination.exists():
        raise FileExistsError(destination)
    reports = {}
    for group, cases in fixed_weather(split).items():
        report = score(model, tokenizer, cases, results=group == 'results')
        if group != 'results' and 'tool_call' in cases[0]['messages'][1]:
            score_orders(model, tokenizer, cases, report['rows'])
        reports[group] = report

    # Unused rows are a development diagnostic, never a locked test set.
    if split == 'validation':
        cases, exposure = familiar_tools(data, step, cursor)
        if cases:
            reports['low_exposure'] = score(model, tokenizer, cases)
            reports['low_exposure']['exposure'] = exposure

    for group, report in reports.items():
        rows = report['rows']
        print(group, len(rows), {key: sum(row[key] for row in rows) for key in (
            'name_exact', 'call_exact', 'legal_call', 'false_call', 'end_to_end') if key in rows[0]})
    with destination.open('x') as output:
        json.dump(reports, output, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('adapted', type=Path)
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args()
    with lock_run(args.adapted):
        run(args.snapshot, args.data_dir, args.adapted, 'confirmation' if args.confirmation else 'validation')
