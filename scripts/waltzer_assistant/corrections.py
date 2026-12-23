"""Can the spaced-argument assistant distinguish a confirmed change from a rejected suggestion?

uv run --locked python scripts/waltzer_assistant/corrections.py balanced --steps 100
"""

import argparse
from itertools import batched, permutations, product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import torch

from adapt import DEVICE, SETTINGS, assess, inputs, update
from assess import evaluate
from bindings import digest
from pretraining.config import PROBE_DATA
from pretraining.trial import _notify
from shared.config import checkpoint_config
from shared.model import LanguageModel
from shared.precision import use_bf16
from rephrase import encode
from scenarios import _PLACES, examples
from tool_calling.batching import pack_batch
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS


# A fixed assistant that can already copy a station into the spaced wire format.
BASE = PROBE_DATA / 'read-copy-s42-b3/snapshot-42000.pt'
ASSISTANT = PROBE_DATA / 'adapt-spaced-read-copy-42000/latest.pt'
DATA = PROBE_DATA / 'assistant-spaced-32k'
BATCH = 16
# Each pair supplies a rejection followed by an acceptance of the second station.
DECISIONS = (
    ('I also considered {b}. Keep my original choice.', 'I also considered {b}. Use that one instead.'),
    ('Another possibility is {b}. Stay with the first station.',
     'Another possibility is {b}. Switch to the second station.'),
    ('I thought about {b}, but decided not to switch.', 'I thought about {b}, and decided to switch.'),
    ('One alternative is {b}. Stick to the initial plan.', 'One alternative is {b}. Go with the alternative.'),
)


def request(case, text, chosen):
    """Keep the catalog and reading fixed. Never include a result that gives away the station."""
    call = case['messages'][1]['tool_call']
    return {'tools': case['tools'], 'execution': {'schema_id': 'probe/tool'}, 'messages': [
        {'role': 'user', 'content': text},
        {'role': 'assistant', 'tool_call': {'name': call['name'], 'arguments': [' ' + chosen]}},
    ]}


def stations(split):
    """Use one catalog per station, ignoring the two alternative observations."""
    return [c for c in examples(split) if c['execution']['schema_id'] == 'probe/tool'][::2]


def lessons(condition, steps):
    """Match stations, answer counts and presentation order, including both mention orders."""
    rng = Random(SETTINGS.seed)
    pool = stations('train')
    for _ in range(steps * BATCH // 4):
        case, other = rng.sample(pool, 2)
        places = [c['messages'][1]['tool_call']['arguments'][0] for c in (case, other)]
        styles = rng.sample(DECISIONS, 2)
        reading = case['messages'][2]['content'].split(':')[0]
        for a, b in permutations(places):
            intro = f'Check the {reading} at {a}. '
            for index, style in enumerate(styles):
                change = condition == 'changes' or index == 0
                text = intro + style[change].format(b=b)
                yield request(case, text, b if change else a)


def questions():
    """Vary only the user's decision within a scene. Test two edits without teaching them."""
    prefixes, suffixes = (bank.split() for bank in _PLACES['validation'])
    for scene, case in enumerate(stations('validation')):
        first, last = case['messages'][1]['tool_call']['arguments'][0].split()
        places = [f'{prefixes[(prefixes.index(first) + i) % len(prefixes)]} '
                  f'{suffixes[(suffixes.index(last) + i) % len(suffixes)]}' for i in range(3)]
        reading = case['messages'][2]['content'].split(':')[0]
        for order, (a, b) in enumerate(permutations(places[:2])):
            intro = f'Check the {reading} at {a}. '
            queries = {
                'familiar': tuple(intro + t.format(b=b) for t in DECISIONS[scene % len(DECISIONS)]),
                'new': (intro + f'I considered {b}, but keep the original station.',
                        intro + f'Actually, make it {b} instead.'),
                'negation': (intro + f'Please do not change it to {b}.',
                             intro + f'Please change it to {b}.'),
                'roles': tuple(f'The alternative is {b}. My original choice was {a}. '
                               f'Check the {reading} at the {choice}.' for choice in ('original station', 'alternative')),
            }
            for kind, texts in queries.items():
                for choice, text in enumerate(texts):
                    yield scene, order, kind, str(choice), choice, [request(case, text, p) for p in (a, b)]

            # A rejection preserves the last accepted choice, not necessarily the first one.
            for one, two in product(range(2), repeat=2):
                text = intro + DECISIONS[0][one].format(b=b) + ' ' + (
                    f'I considered {places[2]}, but keep the current station.',
                    f'Actually, switch to {places[2]} now.')[two]
                target = 2 if two else one
                yield scene, order, 'twice', f'{one}{two}', target, [request(case, text, p) for p in (a, b, places[2])]


def probe(model, tokenizer, cases):
    """Separate ranking the offered places from predicting an exact unassisted tool call."""
    variants = [v for *_, choices in cases for v in choices]
    records = [encode(case, tokenizer) for case in variants]
    if max(len(r.tokens) for r in records) > model.embeddings.context_length + 1:
        raise ValueError('Question exceeds context length.')
    scored = iter(evaluate(model, tokenizer, records, variants, generate=False)['rows'])
    rows = []
    for scene, order, kind, decision, target, choices in cases:
        candidates = [next(scored) for _ in choices]
        logp = [-r['loss']['arguments'][0] for r in candidates]
        best_other = max(v for i, v in enumerate(logp) if i != target)
        right = candidates[target]
        rows.append(dict(scene=scene, order=order, kind=kind, decision=decision, target=target,
                         margin=logp[target] - best_other, logp=logp, name=right['name_exact'],
                         argument=right['arguments_given_name'], call=right['call_exact']))
    return rows


def train(model, tokenizer, records, steps):
    """Teach only the argument and stop, not the tool choice or any response wording."""
    order = list(range(len(records)))
    Random(SETTINGS.seed + 1).shuffle(order)
    training = []
    for i in order:
        row = encode(records[i], tokenizer)
        start = row.tokens.tolist().index(tokenizer.control_token_ids['<DELIMETER>'])
        row.mask[:start + 1] = False
        row.mask[-1] = False  # Stop supervision at EXECUTE, not a synthetic end of document.
        training.append(row)
    if max(len(r.tokens) for r in training) > model.embeddings.context_length + 1:
        raise ValueError('Lesson exceeds context length.')
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS.learning_rate_for_update(1), **ADAMW_OPTIONS)
    scaler = torch.amp.GradScaler('cuda', enabled=not use_bf16())
    started = perf_counter()
    for step, batch in enumerate(batched(training, BATCH, strict=True), 1):
        optimizer.param_groups[0]['lr'] = SETTINGS.learning_rate_for_update(step)
        loss = update(model, optimizer, scaler, pack_batch(batch, DEVICE))
        if step % 100 == 0:
            _notify(f'WATCHDOG=1\nSTATUS=station corrections {step}/{steps} loss={loss:.4f}')
    return dict(seconds=perf_counter() - started, order_sha256=digest(order),
                supervised_tokens=sum(int(r.mask.sum()) for r in training), tokens=sum(len(r.tokens) for r in training))


def main():
    """Evaluate isolated assistant copies and check retention on ordinary development cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition', choices=('changes', 'balanced'))
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('Choose a positive number of steps.')
    directory = PROBE_DATA / f'corrections-{args.condition}-{args.steps}'
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    meta = torch.load(BASE, map_location='meta', weights_only=True, mmap=True)['metadata']
    config = checkpoint_config(meta['settings'])
    tokenizer, splits, identity = inputs(BASE, DATA, meta, config.context_length)
    saved = torch.load(ASSISTANT, map_location='cpu', weights_only=True, mmap=True)
    if saved['identity'] != identity or saved['step'] != 6000:
        raise ValueError('Expected the matching 6,000-step spaced assistant.')
    torch.manual_seed(SETTINGS.seed)
    model = LanguageModel(meta['vocab_size'], config).cuda()
    model.load_state_dict(saved['model'], strict=True)
    del saved
    cases = list(questions())
    records = list(lessons(args.condition, args.steps))
    report = dict(condition=args.condition, steps=args.steps, seed=SETTINGS.seed, assistant_sha256=_sha256(ASSISTANT),
                  training_sha256=digest(records), questions_sha256=digest(cases), before=probe(model, tokenizer, cases))
    report.update(train(model, tokenizer, records, args.steps))
    report['after'] = probe(model, tokenizer, cases)
    with TemporaryDirectory(dir=PROBE_DATA) as temporary:
        output = Path(temporary)
        assess(model, tokenizer, DATA, output, splits, 'validation', args.steps, Event())
        with (output / 'report.json').open('x') as stream:
            json.dump(report, stream, allow_nan=False)
        output.rename(directory)


if __name__ == '__main__':
    main()
