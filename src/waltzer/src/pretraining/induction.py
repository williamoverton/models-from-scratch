"""Measure unrestricted greedy recall of arbitrary lists from a frozen checkpoint."""

import argparse
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import random
from statistics import fmean

from model_tokenizer import Tokenizer
import torch
from torch.nn import functional as F

from shared.precision import autocast

from .draft import build_model
from .train_tokenizer import TOKENIZER
from .trial import checkpoint_config


_BANKS = (
    (7183, 'hat sun dog apple spoon clock shirt pencil door boat lamp tree stone bell horse egg '
           'sock house chair glass cloud orange bicycle bird knife leaf box ring bread shoe river '
           'book train fish wall blanket hammer cup cat moon plate truck flower coat bridge star key'),
    (9239, 'cap beach mouse pear fork watch dress pen gate ship candle bush rock drum cow cake '
           'glove school table bottle mountain banana car duck sword branch bag coin cheese boot lake '
           'letter bus snake fence pillow nail bowl rabbit planet pan wheel rose jacket road shell lock'),
)
_VARIANTS = ('distinct', 'shared', 'gap')
_GAP = (
    'The local council met on Tuesday to discuss the opening hours of the public library. '
    'For many years the library had closed at five in the afternoon on every day except Friday. '
    'People who worked in the city said that this left them very little time to visit during the week. '
    'The staff had kept a record of the number of visitors at different times of day since the start of March. '
    'The figures showed that very few people came in during the first hour of the morning. '
    'One member suggested opening an hour later and staying open until six instead. '
    'After a short discussion the council agreed to try the new hours for three months starting in June. '
    'At the end of that period the staff would report on attendance and the council would decide whether to make the change permanent.\n'
)


def _cases(tokenizer, context_length, final):
    """Repeat either list's opening, sometimes sharing the same two leading items."""
    encode = tokenizer.encode
    seed, bank = _BANKS[final]
    rng = random.Random(seed)
    words = [w for w in bank.split() if encode(' ' + w)[0] != encode(' ')[0]]
    orders = ['AB', 'BA'] * 32
    rng.shuffle(orders)
    gap_length = len(encode(_GAP))
    if not 150 <= gap_length <= 250:
        raise ValueError(f'Unexpected gap length: {gap_length}')
    for group, order in enumerate(orders):
        sample = rng.sample(words, 12)
        for variant in _VARIANTS:
            lists = {'A': sample[:6], 'B': sample[6:]}
            if variant == 'shared':
                lists[order[1]][:2] = lists[order[0]][:2]
            blocks = {k: f'Group {k}:\n' + ''.join(f'- {w}\n' for w in v) for k, v in lists.items()}
            history = ''.join(blocks[k] for k in order) + (_GAP if variant == 'gap' else '')
            for position, query in enumerate(order, 1):
                target, ends = [], []
                for i, word in enumerate(lists[query][2:]):
                    target.extend(encode(('-' if i else '') + f' {word}\n'))
                    ends.append(len(target))
                prefix = f'Group {query}:\n- {lists[query][0]}\n- {lists[query][1]}\n-'
                prompt = history + prefix
                ids = encode(prompt)
                if encode(history + blocks[query]) != ids + target:
                    raise ValueError(f'Unstable item boundary: {prompt!r}')
                if len(ids) + len(target) - 1 > context_length:
                    raise ValueError(f'Group {group} ({variant}) exceeds context length')
                yield ids, dict(group=group, variant=variant, order=order, query=query, position=position,
                                prompt=prompt, target_ids=target, item_ends=ends)


@torch.inference_mode()
def _score(model, batch):
    """Select only causal positions immediately before gold tokens, never padding."""
    sequences, rows, steps = [], [], []
    for row, (prompt, case) in enumerate(batch):
        sequence = prompt + case['target_ids']
        sequences.append(sequence)
        rows.extend([row] * len(case['target_ids']))
        steps.extend(range(len(prompt) - 1, len(sequence) - 1))
    width = max(map(len, sequences))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in sequences], device='cuda')
    rows, steps = torch.tensor(rows, device='cuda'), torch.tensor(steps, device='cuda')
    inputs = ids[:, :-1].contiguous()
    with autocast():
        logits = model.scores(inputs, model.hidden(inputs), (rows, steps))
    losses = F.cross_entropy(logits.float(), ids[rows, steps + 1], reduction='none').tolist()
    greedy = logits.argmax(-1).tolist()
    start = 0
    for _, case in batch:
        target = case['target_ids']
        stop = start + len(target)
        predictions = greedy[start:stop]
        error = next((i for i, token in enumerate(target) if token != predictions[i]), len(target))
        token_nll = losses[start:stop]
        case.update(greedy_ids=predictions, token_nll=token_nll, nll=sum(token_nll),
                    first_token=error > 0, complete_items=sum(end <= error for end in case['item_ends']))
        start = stop


def _summary(cases):
    """Credit only item prefixes completed before the first greedy error."""
    return dict(count=len(cases), first_token=fmean(c['first_token'] for c in cases),
                prefix_accuracy=[fmean(c['complete_items'] >= n for c in cases) for n in range(1, 5)],
                mean_items=fmean(c['complete_items'] for c in cases),
                nll_per_token=sum(c['nll'] for c in cases) / sum(len(c['target_ids']) for c in cases))


def main() -> None:
    """Score paired prompts on a frozen 32K base without adapting its weights."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    split = 'final' if args.final else 'periodic'
    output = args.checkpoint.parent / f'induction-{split}-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    if meta['vocab_size'] != 32768 or sha256(TOKENIZER.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Expected a checkpoint with the matching 32K tokenizer.')
    config = checkpoint_config(meta['settings'])
    examples = list(_cases(Tokenizer.load(TOKENIZER), config.context_length, args.final))
    model = build_model(meta['vocab_size'], config, pass_conditioning=meta.get('pass_conditioning', False)).cuda().eval()
    model.load_state_dict(saved['model'])
    for batch in batched(sorted(examples, key=lambda pair: len(pair[0]) + len(pair[1]['target_ids'])), 16):
        _score(model, batch)
    cases = [case for _, case in examples]
    summary = {}
    for variant in _VARIANTS:
        subset = [c for c in cases if c['variant'] == variant]
        summary[variant] = dict(overall=_summary(subset), first=_summary(subset[::2]), second=_summary(subset[1::2]))
    result = dict(checkpoint=str(args.checkpoint), kind=saved['kind'], step=step, split=split,
                  tokenizer_sha256=meta['tokenizer_sha256'], seed=_BANKS[args.final][0], summary=summary, cases=cases)
    payload = json.dumps(result, allow_nan=False)
    with output.open('x') as stream:
        stream.write(payload)
    print(output)
    for variant, scores in summary.items():
        print(variant, scores['overall'])


if __name__ == '__main__':
    main()
