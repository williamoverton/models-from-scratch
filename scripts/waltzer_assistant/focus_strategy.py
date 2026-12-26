"""Compare supervised working choices with paired greedy decisions from a frozen assistant.

uv run --locked python scripts/waltzer_assistant/focus_strategy.py "$checkpoint" --blocks 80
uv run --locked python scripts/waltzer_assistant/focus_strategy.py "$checkpoint" --audit
uv run --locked python scripts/waltzer_assistant/focus_strategy.py "$checkpoint" --audit-direction
uv run --locked python scripts/waltzer_assistant/focus_strategy.py "$checkpoint" --audit-subtotal
Mining never uses evaluation results. A block contains 36 six-question scenes and 24 rehearsal batches.
"""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from random import Random
from time import monotonic

import cf_subtotal
import focus_direction
from cf_plan import _checked, _key, completion, lesson, operation, prefix
from focus_panel import _digest, cases, check_group, held_out
from focus_plan import NUMBERS, QUESTIONS, replay, scene
from lesson_plan import Plan
from posttrain import _state
from rollouts import generate, outcome
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


class Opening:
    """Intervene once in one greedy batch without supplying any operation or answer."""

    def __init__(self, model, marker, enabled):
        self.embeddings = model.embeddings
        self.hidden = model.hidden
        self.model = model
        self.marker = marker
        self.enabled = enabled
        self.first = True

    def scores(self, *inputs):
        """Keep logits finite for the runtime's validity check; verify the intervention below."""
        logits = self.model.scores(*inputs)
        if self.first:
            self.first = False
            extreme = logits.amax(1) + 128 if self.enabled else logits.amin(1) - 128
            logits[:, self.marker] = extreme
        return logits


def alternatives(model, tokenizer, cases):
    """Decode both complete turns independently and intervene only at the first position."""
    marker = tokenizer.control_token_ids['<THINK>']
    prompts = [prefix(tokenizer, c) for c in cases]
    menus = [c['tools'] for c in cases]
    results = []
    for enabled in (False, True):
        turns = generate(Opening(model, marker, enabled), tokenizer, prompts, menus, batch_size=len(cases))
        if any((t.tokens[0] == marker) != enabled for t in turns):
            raise ValueError('The requested mode was not generated')
        results.append(turns)
    return zip(prompts, *results, strict=True)


def _demonstration(cases, case):
    """Use arithmetic from the generator, not an unverified model-generated explanation."""
    if 'plan' in case:
        return case['plan']
    task = case['task']
    if task == 'intermediate':
        last = next(c for c in cases if c['task'] == 'final')
        return last['plan'].split('=')[0]
    return {'initial': 'read opening count', 'other': 'check second subject', 'extract': 'identify name',
            'binary': 'check statement', 'review': 'match review', 'time': 'read time',
            'code': 'match code', 'named': 'match name'}[task]


def _label(tokenizer, siblings, case, prompt, direct, think, counts, pairs):
    """Prefer direct ties, retain gold demonstrations on double misses and mine strict wins only."""
    plain, worked = outcome(case, direct), outcome(case, think)
    decision = ('neither', 'think', 'direct', 'both')[2 * int(plain) + int(worked)]
    manual = 'plan' in case
    empirical = not plain and (worked or manual)
    counts.update([decision])
    counts.update(manual=manual, learned=empirical, changed=manual != empirical,
                  direct_invalid='error' in direct.response, think_invalid='error' in think.response)
    if plain != worked and 'error' not in direct.response and 'error' not in think.response:
        winner, loser = (direct, think) if plain else (think, direct)
        # Only genuinely stopped, valid continuations under the same prompt enter the offline comparison.
        pairs.append({'prompt': prompt, 'chosen': winner.tokens, 'rejected': loser.tokens,
                      'task': case['task'], 'pair': case['pair']})
        counts['preferences'] += 1
        counts['preferred_think'] += int(worked)
    final = completion(tokenizer, case['target'])
    extended = final
    if manual or empirical:
        extended = operation(tokenizer, {'plan': _demonstration(siblings, case)}) + final
        _checked(tokenizer, case, extended)
    return lesson(prompt, extended if manual else final), lesson(prompt, extended if empirical else final)


def _block(model, tokenizer, block, stats, excluded, pairs):
    """Run matched prompts in length buckets, then restore the fixed shuffled lesson order."""
    numbers = set(NUMBERS)
    items = []
    for family in QUESTIONS:
        for i in range(12):
            siblings = scene(family, 4000 + 12 * block + i)
            check_group(tokenizer, siblings, numbers)
            for case in siblings:
                prompt = prefix(tokenizer, case)
                key = _key(prompt)
                if key in excluded:
                    raise ValueError(f'Held or duplicated strategy problem: {case["pair"]}')
                excluded.add(key)
                items.append((len(prompt), family, siblings, case))
    answers = defaultdict(list)
    items.sort(key=lambda item: item[0])
    for batch in batched(items, 36):
        prompts = [c for _, _, _, c in batch]
        for (_, family, group, case), data in zip(batch, alternatives(model, tokenizer, prompts), strict=True):
            counter = stats[family + ':' + case['task']]
            answers[family].append(_label(tokenizer, group, case, *data, counter, pairs))
    return answers


def mine(checkpoint, blocks):
    """Publish both arms and the associated strict preference pairs from a single policy."""
    if checkpoint.name == 'latest.pt' or not 0 < blocks <= 80:
        raise ValueError('Choose a frozen checkpoint and 1–80 blocks')
    # The supervised forks must inherit Adam moments and their cumulative update count.
    parent = _state(checkpoint)
    if 'total' not in parent or 'plan' not in parent['identity']:
        raise ValueError('Mine from a frozen posttrain.py assistant, not a policy-only checkpoint')
    del parent
    lab = checkpoint.parents[1]
    model, tokenizer = load_assistant(lab, checkpoint)
    held = held_out(lab)
    old = replay(lab, tokenizer, held, 'broad-direct', 16760, 12 * blocks)
    recent = replay(lab, tokenizer, held, 'route-shuffle', 960, 12 * blocks)
    path = lab / 'focus-pairs.jsonl'
    stats = defaultdict(Counter)
    rng = Random(311)
    start = monotonic()
    with ExitStack() as stack:
        arms = [Plan(lab, 'focus-' + name, stack) for name in ('manual', 'empirical')]
        writer = stack.enter_context(path.open('x'))
        for block in range(blocks):
            pairs = []
            answers = _block(model, tokenizer, block, stats, held, pairs)
            for pair in pairs:
                print(json.dumps(pair, separators=(',', ':')), file=writer)
            schedule = []
            for family, lessons in answers.items():
                rng.shuffle(lessons)
                for batch in batched(lessons, 6, strict=True):
                    schedule.append((family, list(zip(*batch, strict=True))))
            for source in (old, recent):
                for _ in range(12):
                    family, batch = next(source)
                    schedule.append(('review_' + family, (batch, batch)))
            rng.shuffle(schedule)
            for family, batches in schedule:
                for arm, batch in zip(arms, batches, strict=True):
                    arm.add(family, batch, shared=family.startswith('review_'))
            if block == 0 or (block + 1) % 10 == 0:
                print('MINING', block + 1, round(monotonic() - start, 2), sum(stats.values(), Counter()), flush=True)
        for arm in arms:
            arm.finish()
    totals = sum(stats.values(), Counter())
    report = {'parent': _sha256(checkpoint), 'sha256': _sha256(path), 'by_task': stats, 'total': totals,
              'seconds': monotonic() - start, 'blocks': blocks}
    with path.with_suffix('.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print('MINED', path, totals, report['seconds'], flush=True)


def audit(checkpoint, suite):
    """Separate opening mistakes from cases neither greedy continuation can solve."""
    lab = checkpoint.parents[1]
    location = lab / 'reports'
    label = f'{checkpoint.parent.name}-{checkpoint.stem}'
    baseline = json.loads((location / f'{suite}-{label}.json').read_bytes())
    if suite == 'focus-dev':
        panel = list(cases('dev'))
    elif suite == 'focus-direction':
        panel = list(focus_direction.cases())
    else:
        panel = list(cf_subtotal.cases())
    if baseline['sha256'] != _sha256(checkpoint) or _digest(panel) != baseline['panel']:
        raise ValueError('Use the same checkpoint and development prompts as the unconstrained evaluation')
    items = [(case, row) for case, row in zip(panel, baseline['rows'], strict=True)
             if suite != 'focus-dev' or case['pair'].startswith(('people-', 'lang-'))]
    model, tokenizer = load_assistant(lab, checkpoint)
    items.sort(key=lambda item: len(prefix(tokenizer, item[0])))
    stats = defaultdict(Counter)
    for batch in batched(items, 36):
        choices = alternatives(model, tokenizer, [case for case, _ in batch])
        for (case, ordinary), (_, direct, think) in zip(batch, choices, strict=True):
            a, b = outcome(case, direct), outcome(case, think)
            worked = ordinary['planned']
            stats[case['task']].update(n=1, natural=ordinary['ok'], planned=worked, direct=a, think=b,
                                       possible=a or b, neither=not a and not b,
                                       underuse=b and not a and not worked, overuse=a and not b and worked,
                                       inconsistent=(b if worked else a) != ordinary['ok'])
    name = 'focus-opening' if suite == 'focus-dev' else f'{suite}-opening'
    with (location / f'{name}-{label}.json').open('x') as stream:
        json.dump({'sha256': baseline['sha256'], 'panel': baseline['panel'], 'stats': stats}, stream)
    print('OPENINGS', label, sum(stats.values(), Counter()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--blocks', type=int)
    action.add_argument('--audit', dest='suite', action='store_const', const='focus-dev')
    action.add_argument('--audit-direction', dest='suite', action='store_const', const='focus-direction')
    action.add_argument('--audit-subtotal', dest='suite', action='store_const', const='subtotal')
    args = parser.parse_args()
    if args.suite:
        audit(args.checkpoint, args.suite)
    else:
        mine(args.checkpoint, args.blocks)
