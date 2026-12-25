"""Compare ordinary loss to retaining every action decision but fewer target continuations.

uv run --locked python scripts/waltzer_assistant/priority_plan.py "$lab"
The input plans are already word-aligned, so do not convert either output again.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random

import required_fields
from decision_loss import regions
from lesson_plan import BATCH, Plan, _general, encode, original_calls
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_row

_BLOCKS = 120
_MIX = {'v3': 40, 'dispatch': 16, 'new_fields': 6, 'study': 13, 'general': 15, 'skills': 10}
_REPLAY = {
    'dispatch': ('dispatch-words', {'removal', 'public', 'literal', 'composed'}),
    'study': ('assisted-words', {'calculator', 'digits', 'equation', 'quartz', 'ropes'}),
    'skills': ('transfer-words', {'sentiment', 'tracking', 'logic', 'entailment', 'state', 'quantity'}),
}


def _replay(lab, source, families):
    """Use the same previously materialized updates in both runs."""
    path = lab / f'{source}.jsonl'
    if _sha256(path) != json.loads(path.with_suffix('.json').read_bytes())['sha256']:
        raise ValueError(f'Changed plan {source}')
    with path.open() as stream:
        for line in stream:
            family, rows = json.loads(line)
            if family in families:
                yield family, rows


def _schedule(lab, tokenizer):
    """Use fresh v3 draws, new required-key combinations, and shared assistant replay."""
    rng = Random(3551)
    calls = original_calls(lab, _BLOCKS * BATCH * _MIX['v3'], 3551)
    general = _general(lab, tokenizer, skip=120)
    replay = {k: _replay(lab, *args) for k, args in _REPLAY.items()}
    slot = 12000
    stats = Counter()
    for _ in range(_BLOCKS):
        order = list(Counter(_MIX).elements())
        rng.shuffle(order)
        for source in order:
            if source in replay:
                family, rows = next(replay[source])
            else:
                family = source
                if source == 'v3':
                    raw = [next(calls) for _ in range(BATCH)]
                elif source == 'new_fields':
                    raw = [encode(tokenizer, case) for case in required_fields.group(slot)]
                    slot += 1
                else:
                    family, raw = next(general)
                rows = [spaced_row(tokenizer, family, r, stats) for r in raw]
            yield family, rows, source in ('v3', 'new_fields', 'dispatch')


def _prioritize(row, ids, space, rng, counts):
    """Thin only existing supervised positions; never remove input context or add a target."""
    tokens = row['tokens']
    mask = []
    for i, (active, region) in enumerate(zip(row['loss_mask'], regions(tokens, ids, space), strict=True)):
        if not active:
            mask.append(False)
            continue
        # The first word of a post-result sentence is not the decision to call, ask or answer.
        choice = region == 'decision' and tokens[i - 2] != ids['<TOOL_RESULT_END>']
        critical = choice or region in ('name_start', 'argument_start')
        keep = critical or rng.randrange(4) == 0
        mask.append(keep)
        counts['all'] += 1
        counts['kept'] += keep
        counts['decision'] += critical
    if not any(mask):
        raise ValueError('Empty supervision after thinning')
    return {'tokens': tokens, 'loss_mask': mask}


def prepare(lab):
    """Use the existing trainer's ignore mask instead of introducing another loss implementation."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    ids = tokenizer.control_token_ids
    space, = tokenizer.encode(' ')
    rng = Random(894)
    counts = Counter()
    with ExitStack() as stack:
        full = Plan(lab, 'uniform-words', stack)
        focused = Plan(lab, 'priority-words', stack)
        for family, batch, intervene in _schedule(lab, tokenizer):
            full.add(family, batch, shared=not intervene)
            if intervene:
                batch = [_prioritize(row, ids, space, rng, counts) for row in batch]
            focused.add(family, batch, shared=not intervene)
        full.finish()
        focused.finish()
    print('Action targets', counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
