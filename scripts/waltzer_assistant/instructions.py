"""Compare literal responses on two assistants trained on the same questions.

After evaluating basic.py on the same snapshot and step count:
snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_assistant/instructions.py "$snapshot" --steps 512
"""

import argparse
import json
from pathlib import Path

import torch

from answer_formats import amazon_case, instruction_batches, instruction_cases
from assess import _greedy_answers
from basic import RECIPE, conversation, copy_identity, curriculum, evaluate, lesson, normalized, teach, validated_copy
from bindings import training_copy
from pretraining.train_tokenizer import TOKENIZER
from pretraining.config import PROBE_DATA
from rephrase import encode
from shared.precision import autocast
from simple_cases import amazon_reviews, cases
from tool_calling.prepare_data import _sha256


def format_lesson(tokenizer, kind, turns):
    """Only exact-output lessons omit the normal leading space after the assistant marker."""
    if kind == 'contract':
        return encode(conversation(kind, turns), tokenizer)
    return lesson(tokenizer, kind, turns)


def grade(case, text, clean):
    """Require literal equality and EOD. Loose meaning is diagnostic, never app success."""
    labels = case['labels']
    target = labels[0 if case['positive'] else 1]
    word = 'yes' if case['positive'] else 'no'
    return dict(case, target=target, generated=text, clean_stop=clean,
                format_ok=clean and text in labels,
                meaning_ok=clean and normalized(text) in ([target.lower()], [word]),
                exact=clean and text == target)


@torch.inference_mode()
def measure(model, tokenizer, examples):
    """Try the same unrestricted greedy decoder on every prompt, including remapped labels."""
    model.eval()
    prompts = [conversation(case['kind'], [(case['prompt'], '')]) for case in examples]
    with autocast():
        answers = _greedy_answers(model, tokenizer, prompts, suppress_role=False)
    return [grade(case, *reply) for case, reply in zip(examples, answers, strict=True)]


def main():
    """Train an independent copy or compare both frozen assistants on confirmation prompts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    # 64 updates give every direct-question polarity a full set of 48 formats.
    if args.steps <= 0 or args.steps % 64 or not torch.cuda.is_available():
        parser.error('Use a positive multiple of 64 updates and a CUDA device')
    snapshot = args.snapshot
    base = torch.load(snapshot, map_location='meta', weights_only=True, mmap=True)
    step = base['step'] if base['kind'] == 'best' else base['progress']['step']
    suffix = f'{step}-{args.steps}'
    split = 'confirmation' if args.final else 'validation'
    weights = snapshot.with_name(f'instructions-{suffix}.pt')
    output = snapshot.with_name(f'instructions-{split}-{suffix}.json')
    for path in [output] if args.final else [output, weights]:
        if path.exists() or path.is_symlink():
            parser.error(f'Refusing to overwrite {path}')

    # Check the control's provenance before spending any updates on its counterpart.
    metadata, tokenizer, model, optimizer, scaler = training_copy(snapshot, TOKENIZER)
    original = curriculum(args.steps)
    control, control_hash = validated_copy(snapshot.with_name(f'basic-{suffix}.pt'),
                                           snapshot.with_name(f'basic-validation-{suffix}.json'),
                                           copy_identity(snapshot, metadata, step, original))
    batches = instruction_batches(original, RECIPE.seed)
    identity = copy_identity(snapshot, metadata, step, batches)
    if args.final:
        previous = snapshot.with_name(f'instructions-validation-{suffix}.json')
        if json.loads(previous.read_text())['control_sha256'] != control_hash:
            parser.error('The control changed since validation')
        saved, digest = validated_copy(weights, previous, identity)
        model.load_state_dict(saved['model'])
        progress = saved['progress']
    else:
        progress, _ = teach(model, tokenizer, optimizer, scaler, batches, make_lesson=format_lesson)
        with weights.open('xb') as stream:
            torch.save(dict(identity=identity, progress=progress, model=model.state_dict()), stream)
        digest = _sha256(weights)
    del optimizer, scaler

    examples = list(instruction_cases(split))
    if args.final:
        examples.extend(amazon_case(row) for row in amazon_reviews(PROBE_DATA / 'sentiment-uci.zip'))
    instructed = measure(model, tokenizer, examples)
    # Check if demanding strict outputs harmed ordinary conversation.
    ordinary = evaluate(model, tokenizer, cases(split))
    model.load_state_dict(control['model'])
    plain = measure(model, tokenizer, examples)
    report = dict(**identity, weights_sha256=digest, control_sha256=control_hash, split=split,
                  progress=progress, instructed=instructed, control=plain, ordinary=ordinary)
    with output.open('x') as stream:
        json.dump(report, stream, allow_nan=False)
    for name, rows in [('control', plain), ('instructed', instructed)]:
        upper = [row for row in rows if row['variant'] == 'upper' and row['kind'] != 'amazon']
        print(name, f'YES/NO only, n={len(upper)}',
              {key: sum(row[key] for row in upper) for key in ('format_ok', 'meaning_ok', 'exact')})


if __name__ == '__main__':
    main()
