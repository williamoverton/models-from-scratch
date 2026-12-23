"""Teach short conversations on a fresh trial copy, then measure free answers and paired preferences.

snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_assistant/basic.py "$snapshot" --steps 512
"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

import pyarrow.parquet as pq
import torch

from adapt import DEVICE, SETTINGS, update
from assess import _greedy_answers
from bindings import training_copy
from pretraining.train_tokenizer import TOKENIZER
from pretraining.config import PROBE_DATA
from rephrase import encode
from shared.precision import autocast
from simple_cases import amazon_reviews, cases, readings
from tool_calling.batching import IGNORE_TARGET, pack_batch
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS
from tool_calling.validation import token_losses


RECIPE = replace(SETTINGS, batch_size=16)


def conversation(kind, turns):
    """Frame the user with a space; pass through generated assistant history verbatim."""
    messages = []
    for question, answer in turns:
        messages.extend([{'role': 'user', 'content': ' ' + question}, {'role': 'assistant', 'content': answer}])
    return {'tools': [], 'messages': messages, 'execution': {'schema_id': kind}}


def lesson(tokenizer, kind, turns):
    """One prediction per prefix: previous replies are history, not another loss term."""
    # Let leading-space words occupy the same tokens as in the supplied text.
    record = encode(conversation(kind, [(q, ' ' + a) for q, a in turns]), tokenizer)
    marker = tokenizer.control_token_ids['<ASSISTANT>']
    last = (record.tokens == marker).nonzero()[-1].item()
    record.mask[:last + 1] = False
    return record


def curriculum(steps):
    """Teach equal numbers of replies per task, including clean stops at either turn."""
    rng = Random(RECIPE.seed)
    batches = []
    while len(batches) < steps:
        pools = {}
        for case in cases('train', shuffle=rng):
            turns = case['turns']
            pools.setdefault(case['kind'], []).extend(turns[:i + 1] for i in range(len(turns)))
        # A new name/food/city assignment every 16 batches discourages memorized pairs.
        for pool in pools.values():
            rng.shuffle(pool)
        for start in range(0, 64, 4):
            batches.append([(kind, turns) for kind in sorted(pools) for turns in pools[kind][start:start + 4]])
            if len(batches) == steps:
                break
    return batches


def teach(model, tokenizer, optimizer, scaler, batches, *, make_lesson=lesson):
    """Record early transfer at the end of warmup as well as the final update."""
    model.train()
    progress, early = [], []
    started = perf_counter()
    for step, batch in enumerate(batches, 1):
        records = [make_lesson(tokenizer, kind, turns) for kind, turns in batch]
        lr = RECIPE.learning_rate_for_update(step)
        optimizer.param_groups[0]['lr'] = lr
        loss = update(model, optimizer, scaler, pack_batch(records, DEVICE))
        if step % RECIPE.eval_interval == 0 or step == len(batches):
            progress.append(dict(step=step, loss=loss, lr=lr, training_seconds=perf_counter() - started))
            print(progress[-1], flush=True)
        if step == RECIPE.warmup_steps and step < len(batches):
            early = evaluate(model, tokenizer, cases('validation'))
            model.train()
    return progress, early


def margins(model, tokenizer, rows):
    """Sum log probabilities including EOD under the same reference history."""
    for start in range(0, len(rows), 8):
        records = []
        for row in rows[start:start + 8]:
            turns = row['turns']
            question, gold = turns[-1]
            for answer in (gold, row['foil']):
                records.append(lesson(tokenizer, row['kind'], [*turns[:-1], [question, answer]]))
        inputs, targets = pack_batch(records, DEVICE)
        keep = targets != IGNORE_TARGET
        logits = model.scores(inputs, model.hidden(inputs), keep)
        losses = token_losses(logits.unsqueeze(0), targets[keep].unsqueeze(0), 'none')
        totals = losses.new_zeros(targets.shape).masked_scatter_(keep, losses).sum(1)
        yield from (totals[1::2] - totals[::2]).tolist()


def normalized(text):
    """Ignore case, whitespace and punctuation, but not extra words."""
    return re.findall(r'\w+', text.casefold())


def _contains(answer, text):
    """Match a complete sequence of words, not part of a longer word."""
    return ' ' + ' '.join(normalized(answer)) + ' ' in ' ' + ' '.join(normalized(text)) + ' '


def short_dialogues(tokenizer):
    """Use CoQA's first two questions when both answers occur in their evidence."""
    path = PROBE_DATA / 'coqa/data/validation-00000-of-00001.parquet'
    if _sha256(path) != 'd66f4811dd137818923a3db7a629ce3cf9e73977b5e2541471311c1566bf349f':
        raise ValueError('Unexpected CoQA validation split')
    for pair, row in enumerate(pq.read_table(path).to_pylist()):
        story, answers = row['story'], row['answers']
        first, second = row['questions'][:2]
        a, b = answers['input_text'][:2]
        spans = list(zip(answers['answer_start'][:2], answers['answer_end'][:2], strict=True))
        # Exclude yes/no, ambiguous substrings and answers leaked by either question.
        words = [normalized(a), normalized(b)]
        if any(not 1 <= len(w) <= 3 or w in (['yes'], ['no'], ['unknown']) for w in words):
            continue
        if _contains(a, b) or _contains(b, a) or any(_contains(x, first + ' ' + second) for x in (a, b)):
            continue
        if not all(0 <= l < r <= len(story) and _contains(x, story[l:r])
                   for x, (l, r) in zip((a, b), spans, strict=True)):
            continue

        # Keep the evidence in document order and merge any overlap.
        (start, end), (left, right) = sorted(spans)
        evidence = (story[start:max(end, right)] if left <= end
                    else story[start:end].strip() + ' ' + story[left:right].strip())
        group = []
        for kind, text in (('story', story), ('spans', evidence), ('none', '')):
            turns = [[(text.strip() + ' ' + first).strip(), a], [second, b]]
            group.append(dict(kind=kind, pair=pair, source=row['source'], turns=turns, foil=a))
        # Reserve space for both generated answers. Never truncate a story.
        if all(len(lesson(tokenizer, case['kind'], case['turns']).tokens) <= 680 for case in group):
            yield from group


@torch.inference_mode()
def evaluate(model, tokenizer, examples):
    """Generate both replies; keep reference-conditioned preferences separate."""
    model.eval()
    rows = [dict(case, generated=[], clean_stop=[]) for case in examples]
    with autocast():
        for turn in range(2):
            active = [row for row in rows if len(row['turns']) > turn]
            prompts = []
            for row in active:
                history = [[row['turns'][i][0], answer] for i, answer in enumerate(row['generated'])]
                # _greedy_answers drops the last assistant message before framing.
                prompts.append(conversation(row['kind'], [*history, [row['turns'][turn][0], '']]))
            for row, (answer, clean) in zip(active, _greedy_answers(model, tokenizer, prompts), strict=True):
                row['generated'].append(answer)
                row['clean_stop'].append(clean)
        for row, margin in zip(rows, margins(model, tokenizer, rows), strict=True):
            hits = [clean and normalized(answer) == normalized(gold)
                    for clean, answer, (_, gold) in zip(row['clean_stop'], row['generated'], row['turns'], strict=True)]
            row.update(exact=all(hits), final_exact=hits[-1], margin=margin)
    return rows


def copy_identity(snapshot, metadata, step, batches):
    """Bind an adapted model to the original weights, exact lessons and training recipe."""
    return dict(base_sha256=_sha256(snapshot), base_step=step, tokenizer_sha256=metadata['tokenizer_sha256'],
                steps=len(batches), settings=asdict(RECIPE), adamw=ADAMW_OPTIONS,
                lessons_sha256=sha256(json.dumps(batches).encode()).hexdigest())


def validated_copy(weights, previous, identity):
    """Reopen only the copy used in the earlier evaluation."""
    validation = json.loads(previous.read_text())
    if validation['weights_sha256'] != _sha256(weights):
        raise ValueError('Weights differ from the validated copy')
    saved = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    if saved['identity'] != identity:
        raise ValueError('Base, tokenizer, lessons or recipe changed')
    return saved, validation['weights_sha256']


def main():
    """Teach an isolated copy or reopen the validated weights for confirmation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--reading', action='store_true', help='Ask follow-ups on an already evaluated copy.')
    args = parser.parse_args()
    if args.steps <= 0 or not torch.cuda.is_available():
        parser.error('Positive steps and CUDA required')
    base = torch.load(args.snapshot, map_location='meta', weights_only=True, mmap=True)
    step = base['step'] if base['kind'] == 'best' else base['progress']['step']
    suffix = f'{step}-{args.steps}'
    split = 'confirmation' if args.final else 'validation'
    weights = args.snapshot.with_name(f'basic-{suffix}.pt')
    reference = args.snapshot.with_name(f'basic-{split}-{suffix}.json')
    output = reference.with_name(f'reading-{split}-{suffix}.json') if args.reading else reference
    reuse = args.final or args.reading
    for path in [output] if reuse else [output, weights]:
        if path.exists() or path.is_symlink():
            parser.error(f'Refusing to overwrite {path}')

    metadata, tokenizer, model, optimizer, scaler = training_copy(args.snapshot, TOKENIZER)
    batches = curriculum(args.steps)
    identity = copy_identity(args.snapshot, metadata, step, batches)
    if reuse:
        previous = reference if args.reading else reference.with_name(f'basic-validation-{suffix}.json')
        if not previous.is_file():
            parser.error(f'Run the primary comparison first: {previous}')
        saved, digest = validated_copy(weights, previous, identity)
        model.load_state_dict(saved['model'])
        progress = saved['progress']
        early = []
    else:
        progress, early = teach(model, tokenizer, optimizer, scaler, batches)
        with weights.open('xb') as stream:
            torch.save(dict(identity=identity, progress=progress, model=model.state_dict()), stream)
        digest = _sha256(weights)
    del optimizer, scaler, batches
    started = perf_counter()
    examples = list(readings(split) if args.reading else cases(split))
    if args.final:
        examples.extend(short_dialogues(tokenizer) if args.reading else amazon_reviews(PROBE_DATA / 'sentiment-uci.zip'))
    rows = evaluate(model, tokenizer, examples)
    report = dict(**identity, weights_sha256=digest, split=split, progress=progress, rows=rows,
                  early=early, evaluation_seconds=perf_counter() - started)
    text = json.dumps(report, allow_nan=False)
    with output.open('x') as stream:
        stream.write(text + '\n')
    print(f'{output}: {sum(row["exact"] for row in rows)}/{len(rows)} exact')


if __name__ == '__main__':
    main()
