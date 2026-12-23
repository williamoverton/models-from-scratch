"""Compare grouped and shuffled next-token updates on two-person possession stories.

snapshot=trained-models/waltzer-rd-20261218/read-base-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_assistant/bindings.py "$snapshot" paired --steps 512
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from typing import NamedTuple

from model_tokenizer import Tokenizer
import torch

from adapt import DEVICE, SETTINGS, update
from pretraining.coherence import _probes, transfer
from pretraining.train_tokenizer import TOKENIZER
from shared.config import checkpoint_config
from shared.model import LanguageModel
from shared.precision import autocast, use_bf16
from tool_calling.batching import IGNORE_TARGET
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS


TRAIN_NAMES = 'John Mary Peter Susan George David Paul James Sarah Jane Anna Tom Robert Rose Jack Lisa'.split()
TEST_NAMES = 'Henry Grace Daniel Emma Alice Charles Helen William Laura Frank Michael Kate'.split()
TRAIN_WORDS = 'book ball cup pen bag key box hat watch phone coin card ring knife map glass bottle stick camera brush plate shoe'.split()
TEST_WORDS = 'paper stone letter ticket flag gun guitar drum sword shield basket chain rope mirror bell clock pencil toy radio flower'.split()
STORIES = (
    '{a} has the {x}. {b} has the {y}.',
    '{a} picked up the {x}, and {b} picked up the {y}.',
    '{a} took the {x} while {b} took the {y}.',
    '{a} is holding the {x}. {b} is holding the {y}.',
)
FILLER = (
    'It was a warm day in early summer.',
    'A few people were waiting outside the building.',
    'The sun was still high in the sky.',
    'There was a small park across the road.',
    'The air was quiet and the streets were empty.',
    'A light wind came in through the open window.',
    'Music was playing somewhere in the distance.',
    'It was nearly time to leave for home.',
    'The sound of traffic could be heard from the room.',
    'A train passed by on its way to the city.',
)
SPLITS = ('unseen', 'syntax', 'question', 'long', 'trade', 'keep')
# Only the varied curriculum teaches single changes. Never teach two events in a row.
EXTRA_SPLITS = ('exchange', 'retain', 'keep-keep', 'keep-trade', 'trade-keep', 'trade-trade')
BATCH = 16


class Row(NamedTuple):
    """Only the input prefix goes into the model."""
    prefix: list[int]
    answer: int
    alternative: int


def objects(tokenizer, words):
    """Keep distinct, single-token continuations after an article."""
    choices = {}
    for word in words:
        ids = tokenizer.encode(' ' + word)
        if len(ids) == 1:
            choices[ids[0]] = word
    if len(choices) < 2:
        raise ValueError('Too few single-token objects.')
    return list(choices.items())


def scenes(rng, count, names, choices):
    """Draw scene details once so held-out interventions share the same pairs."""
    for _ in range(count):
        yield (rng.sample(names, 2), rng.sample(choices, 2), rng.choice(STORIES),
               rng.sample(FILLER, len(FILLER)))


def rows(tokenizer, scene, split, *, variation=None):
    """Vary assignment first, then query each person in mention order."""
    names, pair, template, filler = scene
    question = 'Now {name} has the'
    middle = filler[0]
    switched = False
    if variation is not None:
        # Keep the same people, objects and scene order as the plain exercise.
        template = variation.choice((template, template, 'the {x} went to {a} and the {y} went to {b}.',
                                     'the {x} belonged to {a}. The {y} belonged to {b}.'))
        question = variation.choice((question, question, 'What is {name} holding? The',
                                     'Which item does {name} have? The'))
        action = variation.choice((None, None, 'kept', 'traded'))
        if action:
            middle += f' Later, {names[0]} and {names[1]} {action} their belongings.'
            switched = action == 'traded'
    elif split == 'syntax':
        template = 'the {x} was given to {a}, whereas the {y} went to {b}.'
    elif split == 'question':
        question = 'What does {name} have? The'
    if split == 'long':
        for sentence in filler[1:]:
            middle += ' ' + sentence
            if len(tokenizer.encode(' ' + middle)) >= 64:
                break
    elif split in ('trade', 'keep', *EXTRA_SPLITS):
        verbs = {'trade': 'traded', 'keep': 'kept', 'exchange': 'exchanged', 'retain': 'retained'}
        for event in split.split('-'):
            middle += f' Then {names[0]} and {names[1]} {verbs[event]} their items.'
            if event in ('trade', 'exchange'):
                switched = not switched

    for assigned in (pair, pair[::-1]):
        # The first name, like the second and the query, starts after a space.
        story = 'After lunch, ' + template.format(a=names[0], b=names[1], x=assigned[0][1], y=assigned[1][1])
        context = f'{story} {middle}'
        if split == 'long' and not 64 <= len(tokenizer.encode(context)) - len(tokenizer.encode(story)) <= 100:
            raise ValueError('Distractor outside requested gap.')
        for query, name in enumerate(names):
            prompt = f'{context} {question.format(name=name)}'
            prefix = tokenizer.encode(prompt)
            correct = 1 - query if switched else query
            for token, word in assigned:
                if tokenizer.encode(prompt + ' ' + word) != prefix + [token]:
                    raise ValueError(f'Not a one-token continuation: {word}')
            yield Row(prefix, assigned[correct][0], assigned[1 - correct][0])


def digest(items):
    """Hash a canonical sequence of token rows or row indices."""
    return sha256(json.dumps(items, separators=(',', ':')).encode()).hexdigest()


def batches(records, order, context_length):
    """Use a common padded width per split, independent of batch membership."""
    width = max(len(row.prefix) for row in records)
    if width > context_length:
        raise ValueError(f'Prompt length {width} exceeds context {context_length}.')
    width = min(context_length, (width + 15) // 16 * 16)
    for start in range(0, len(order), BATCH):
        inputs, labels, alternatives = [], [], []
        for index in order[start:start + BATCH]:
            prefix, answer, alternative = records[index]
            padding = width - len(prefix)
            inputs.append(prefix + [0] * padding)
            labels.append([IGNORE_TARGET] * (len(prefix) - 1) + [answer] + [IGNORE_TARGET] * padding)
            alternatives.append(alternative)
        yield torch.tensor(inputs, device=DEVICE), torch.tensor(labels, device=DEVICE), alternatives


def choice_scores(model, groups, group_size):
    """Compare each target to its alternative and to the entire vocabulary."""
    metrics = []
    for tokens, targets, alternatives in groups:
        keep = targets != IGNORE_TARGET
        with autocast():
            logits = model.scores(tokens, model.hidden(tokens), keep).float()
        answer = targets[keep]
        index = torch.arange(len(answer), device=DEVICE)
        margin = logits[index, answer] - logits[index, alternatives]
        hit = logits.argmax(dim=1) == answer
        metrics.append(torch.stack((margin, hit), dim=1))
    values = torch.cat(metrics).reshape(-1, group_size, 2).tolist()
    return [[{'margin': margin, 'hit': bool(hit)} for margin, hit in group] for group in values]


@torch.inference_mode()
def evaluate(model, tokenizer, held_out):
    """Return four scores per scene, ordered by assignment then queried person."""
    model.eval()
    scores = {split: choice_scores(model, groups, 4) for split, groups in held_out.items()}
    # The existing numeric and language probes have no possession training templates.
    with autocast():
        pairs = list(_probes(model, tokenizer, DEVICE, final=False))
        language = transfer(model, tokenizer, final=False)
    model.train()
    return scores, pairs, language


def training_copy(snapshot, tokenizer_path):
    """Load the snapshot into an independent FP32 model with a fresh assistant optimizer."""
    base = torch.load(snapshot, map_location='cpu', weights_only=True, mmap=True)
    metadata = base['metadata']
    config = checkpoint_config(metadata['settings'])
    tokenizer = Tokenizer.load(tokenizer_path)
    if not (metadata['vocab_size'] == tokenizer.vocab_size == 32768
            and _sha256(tokenizer_path) == metadata['tokenizer_sha256']):
        raise ValueError('Expected the frozen 32K trial tokenizer.')
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in base['model'].values()):
        raise ValueError('Expected an FP32 model snapshot.')
    torch.manual_seed(SETTINGS.seed)
    model = LanguageModel(tokenizer.vocab_size, config).to(DEVICE)
    model.load_state_dict(base['model'], strict=True)
    del base
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS.learning_rate_for_update(1),
                                  **ADAMW_OPTIONS)
    return metadata, tokenizer, model, optimizer, torch.amp.GradScaler('cuda', enabled=not use_bf16())


def training_rows(tokenizer, order, steps, varied):
    """Return canonical rows and their presentation order, independently auditable."""
    seed = SETTINGS.seed
    combined = order in ('staged', 'mixed')
    n = steps * (BATCH // 4)
    train = scenes(Random(seed), n // 2 if combined else n, TRAIN_NAMES, objects(tokenizer, TRAIN_WORDS))
    if combined:
        # Match the original two exercises exactly, including the underlying scenes.
        train = list(train)
    records = []
    for vary in (False, True) if combined else (varied,):
        variation = Random(seed + 3) if vary else None
        records.extend(row for scene in train for row in rows(tokenizer, scene, 'train', variation=variation))

    indices = list(range(len(records)))
    rng = Random(seed + 1)
    if order == 'mixed':
        rng.shuffle(indices)
    elif order in ('shuffled', 'staged'):
        # Match the shuffled exercise at halfway, including within each stage.
        chunk = len(indices) // (4 if combined else 2)
        indices = [i for start in range(0, len(indices), chunk)
                   for i in rng.sample(range(start, start + chunk), chunk)]
    return records, indices


def run(snapshot, order, steps, varied):
    """Adapt in memory with a fresh optimizer and fixed held-out probes."""
    metadata, tokenizer, model, optimizer, scaler = training_copy(snapshot, TOKENIZER)
    context_length = metadata['settings']['context_length']
    seed = SETTINGS.seed
    records, indices = training_rows(tokenizer, order, steps, varied)
    test = list(scenes(Random(seed + 2), 64, TEST_NAMES, objects(tokenizer, TEST_WORDS)))
    held_out, hashes = {}, {}
    for split in SPLITS + (EXTRA_SPLITS if varied or order in ('staged', 'mixed') else ()):
        examples = [row for scene in test for row in rows(tokenizer, scene, split)]
        hashes[split] = digest(examples)
        held_out[split] = list(batches(examples, range(len(examples)), context_length))
    report = dict(base_sha256=_sha256(snapshot), tokenizer_sha256=metadata['tokenizer_sha256'],
                  order=order, varied=varied, steps=steps, seed=seed, batch_size=BATCH, content_sha256=digest(records),
                  order_sha256=digest(indices), evaluation_sha256=hashes, evaluations=[])
    stream = batches(records, indices, context_length)
    seconds = 0.0
    for step in range(steps + 1):
        if step:
            started = perf_counter()
            optimizer.param_groups[0]['lr'] = SETTINGS.learning_rate_for_update(step)
            tokens, targets, _ = next(stream)
            loss = update(model, optimizer, scaler, (tokens, targets))
            seconds += perf_counter() - started
        if step in (0, steps // 2, steps):
            torch.cuda.synchronize()
            started = perf_counter()
            scores, pairs, language = evaluate(model, tokenizer, held_out)
            report['evaluations'].append(dict(step=step, training_seconds=seconds,
                                              evaluation_seconds=perf_counter() - started,
                                              last_loss=loss if step else None, splits=scores,
                                              context_pairs=pairs, transfer=language))
            print(f'{order} step={step} training_seconds={seconds:.2f}', flush=True)
    return report


def main():
    """Write one exclusive report beside the immutable snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('order', choices=('paired', 'shuffled', 'staged', 'mixed'))
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--varied', action='store_true', help='Vary phrasing and teach single trades or keeps.')
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 2:
        parser.error('--steps must be positive and even')
    if args.varied and args.order in ('staged', 'mixed'):
        parser.error('staged and mixed already include both plain and varied examples')
    if not args.snapshot.is_file():
        parser.error('Expected a snapshot file')
    condition = args.order + ('-varied' if args.varied else '')
    path = args.snapshot.parent / f'bindings-{condition}-{args.steps}.json'
    if path.exists() or path.is_symlink():
        parser.error(f'Report already exists: {path}')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    report = run(args.snapshot, args.order, args.steps, args.varied)
    text = json.dumps(report, allow_nan=False)
    with path.open('x') as output:
        output.write(text + '\n')


if __name__ == '__main__':
    main()
