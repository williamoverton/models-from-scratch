"""Teach two-way intent choice from training requests without showing tool calls.

lab=trained-models/waltzer-rd-20261218
uv run --locked python scripts/waltzer_assistant/intent.py "$lab/read-base-s42-b3/snapshot-76000.pt" "$lab/assistant-32k" "$lab/intent-read-base" --steps 512
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from adapt import SETTINGS, update
from bindings import BATCH, Row, batches, choice_scores, digest, training_copy
from tool_calling.prepare_data import _sha256


SEED = 42
HELD_OUT = 128
LABELS = (' A', ' B')
# Indices refer to the original two (description, request) pairs.
LAYOUT = [dict(display=display, labels=labels, question=q, gold=labels[q])
          for display in ((0, 1), (1, 0)) for labels in ('AB', 'BA') for q in (0, 1)]


def lessons(data, stats, steps):
    """Resolve local names before grouping, keeping each request with its own intent."""
    groups = defaultdict(lambda: defaultdict(dict))
    checksum = sha256()
    with (data / 'structured/train.jsonl').open('rb') as source:
        for line in source:
            checksum.update(line)
            record = json.loads(line)
            schema = record['execution']['schema_id']
            tools, messages = record['tools'], record['messages']
            if (schema.startswith(('probe/', 'stack-exchange/')) or len(tools) < 2
                    or len(messages) < 2 or messages[0]['role'] != 'user'
                    or messages[1]['role'] != 'assistant' or 'tool_call' not in messages[1]
                    or sum('tool_call' in m for m in messages) != 1):
                continue
            offered = {tool['name']: tool['description'].strip() for tool in tools}
            if len(set(offered.values())) != len(tools) or not all(offered.values()):
                continue
            correct = offered[messages[1]['tool_call']['name']]
            key = schema, tuple(sorted(offered.values()))
            groups[key][correct][messages[0]['content']] = None
    if checksum.hexdigest() != stats['structured_sha256']:
        raise ValueError('Structured training data differs from the manifest.')

    rng = Random(SEED)
    by_schema = defaultdict(list)
    for (schema, _), requests in groups.items():
        if len(requests) < 2:
            continue
        # Skip catalogs where a single request led to different first actions.
        queries = [q for group in requests.values() for q in group]
        if len(set(queries)) != len(queries):
            continue
        options = rng.sample(list(requests), 2)
        pairs = [(description, rng.choice(list(requests[description]))) for description in options]
        by_schema[schema].append((schema, *pairs))
    held_out = [rng.choice(by_schema.pop(key)) for key in rng.sample(sorted(by_schema), HELD_OUT)]
    pool = [lesson for group in by_schema.values() for lesson in group]
    count = steps * (BATCH // len(LAYOUT))
    if count > len(pool):
        raise ValueError(f'Need {count} distinct training lessons, found {len(pool)}.')
    return rng.sample(pool, count), held_out


def rows(tokenizer, lessons):
    """Cross display order, label assignment and question, supervising one token."""
    tokens = {label.strip(): tokenizer.encode(label) for label in LABELS}
    if any(len(ids) != 1 for ids in tokens.values()) or tokens['A'] == tokens['B']:
        raise ValueError('Expected distinct single-token answers after a space.')
    for _, *pair in lessons:
        for layout in LAYOUT:
            options = '\n'.join(f"{layout['labels'][i]}: {pair[i][0]}" for i in layout['display'])
            question = pair[layout['question']][1]
            prompt = f'Which option best matches the request?\n{options}\nRequest: {question}\nAnswer:'
            prefix = tokenizer.encode(prompt)
            for label, ids in tokens.items():
                if tokenizer.encode(prompt + ' ' + label) != prefix + ids:
                    raise ValueError(f'Not a one-token continuation: {label}')
            gold = layout['gold']
            other = 'B' if gold == 'A' else 'A'
            yield Row(prefix, tokens[gold][0], tokens[other][0])


def stream(records, context_length):
    """Pad only the two lessons in each update."""
    for start in range(0, len(records), BATCH):
        chunk = records[start:start + BATCH]
        yield from batches(chunk, range(len(chunk)), context_length)


@torch.inference_mode()
def evaluate(model, held_out, diagnostic):
    """Report every label, display order and request combination for each unseen schema."""
    model.eval()
    values = choice_scores(model, diagnostic, len(LAYOUT))
    model.train()
    return [dict(schema_id=lesson[0], rows=scores) for lesson, scores in zip(held_out, values, strict=True)]


def run(snapshot, data, steps, directory):
    """Save a separate intermediate model for subsequent standard assistant adaptation."""
    manifest = json.loads((data / 'manifest.json').read_bytes())
    metadata, tokenizer, model, optimizer, scaler = training_copy(snapshot, data / 'tokenizer.json')
    if metadata['tokenizer_sha256'] != manifest['tokenizer_sha256']:
        raise ValueError('Corpus and snapshot tokenizers differ.')

    stats = manifest['splits']['train']
    train, held_out = lessons(data, stats, steps)
    records = list(rows(tokenizer, train))
    test = list(rows(tokenizer, held_out))
    provenance = dict(intervention='intent', steps=steps, seed=SEED, batch_size=BATCH,
                      base_sha256=_sha256(snapshot), tokenizer_sha256=metadata['tokenizer_sha256'],
                      structured_sha256=stats['structured_sha256'], content_sha256=digest(records),
                      evaluation_sha256=digest(test))
    report = dict(**provenance, layout=LAYOUT, train_schema_ids=[lesson[0] for lesson in train],
                  evaluations=[])
    context_length = metadata['settings']['context_length']
    diagnostic = list(stream(test, context_length))
    training = stream(records, context_length)
    seconds = 0.0
    loss = None
    for step in range(steps + 1):
        if step:
            started = perf_counter()
            optimizer.param_groups[0]['lr'] = SETTINGS.learning_rate_for_update(step)
            tokens, targets, _ = next(training)
            loss = update(model, optimizer, scaler, (tokens, targets))
            seconds += perf_counter() - started
        if step in (0, steps // 2, steps):
            scores = evaluate(model, held_out, diagnostic)
            report['evaluations'].append(dict(step=step, training_seconds=seconds,
                                              last_loss=loss, lessons=scores))
            print(f'intent step={step} training_seconds={seconds:.2f}', flush=True)
    torch.save({'kind': 'waltzer-intent', 'metadata': {**metadata, 'intent': provenance},
                'model': model.state_dict()}, directory / 'adapted.pt')
    report['adapted_sha256'] = _sha256(directory / 'adapted.pt')
    (directory / 'report.json').write_text(json.dumps(report, allow_nan=False) + '\n')


def main():
    """Publish both the learning report and derived weights into a fresh directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        run(args.snapshot, args.data_dir, args.steps, directory)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        directory.rename(output)


if __name__ == '__main__':
    main()
