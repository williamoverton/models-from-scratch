"""Measure real variation under a sampled policy before spending updates on RL.

uv run --locked python scripts/waltzer_assistant/cf_rewards.py "$lab" "$checkpoint"
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import batched
from pathlib import Path

import cf_semantics
import cf_services
import torch
from cf_plan import FAMILIES, completion, operation, prefix
from rollouts import generate, outcome
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant
from tool_calling.turn import Turn

GROUPS = {**FAMILIES, 'services': cf_services.group, 'semantics': cf_semantics.group}
SAMPLES = 4


def draw(step, offset=10000):
    """Cycle five training domains; reserve distinct index ranges for SFT, RL and audit."""
    family = tuple(GROUPS)[step % len(GROUPS)]
    return family, GROUPS[family]('train', offset + step // len(GROUPS))


def sample(model, tokenizer, cases):
    """Return four independent draws per prompt in the input order, without a gold prefix."""
    prompts = [prefix(tokenizer, case) for case in cases]
    repeated = [prompt for prompt in prompts for _ in range(SAMPLES)]
    tools = [case['tools'] for case in cases for _ in range(SAMPLES)]
    turns = generate(model, tokenizer, repeated, tools, sample=True, limit=48)
    return prompts, list(batched(turns, SAMPLES, strict=True))


def _credit(tokenizer, case, tokens):
    """Use the same parser, termination rules and exact reward as an actual rollout."""
    turn = Turn(tokenizer, case['tools'], spaced=True)
    for token in tokens:
        turn.accept(token)
        if turn.response is not None:
            break
    return outcome(case, turn)


def _contrast_check(tokenizer, cases):
    """Compare each real target against incomplete actions and other labels from the scene."""
    counts = Counter()
    for case in cases:
        final = completion(tokenizer, case['target'])
        plan = operation(tokenizer, case)
        for correct in (final, plan + final):
            if not _credit(tokenizer, case, correct):
                raise ValueError('A correct complete target cannot win')
            counts['positives'] += 1
        foils = [final[:-1], plan, plan + final[:-1]]
        for other in cases:
            if other['target'] != case['target']:
                foils.append(plan + completion(tokenizer, other['target']))
        if any(_credit(tokenizer, case, foil) for foil in foils):
            raise ValueError('A wrong or unfinished action was rewarded')
        counts['negatives'] += len(foils)
    return counts


def audit(lab, checkpoint, rounds):
    """Report where outcome RL has signal, and where a supervised lesson is still needed."""
    directory = lab / 'reports'
    directory.mkdir(exist_ok=True)
    path = directory / f'reward-{checkpoint.parent.name}-{checkpoint.stem}.json'
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Audit a distinct immutable policy')
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    torch.manual_seed(616)
    stats = defaultdict(Counter)
    integrity = Counter()
    digest = sha256()
    for i in range(rounds * len(GROUPS)):
        family, cases = draw(i, offset=30000)
        digest.update(json.dumps(cases, sort_keys=True).encode())
        integrity.update(_contrast_check(tokenizer, cases))
        _, samples = sample(model, tokenizer, cases)
        for case, turns in zip(cases, samples, strict=True):
            count = sum(outcome(case, turn) for turn in turns)
            distinct = len({json.dumps(turn.response, sort_keys=True) for turn in turns})
            stats[family].update(prompts=1, mixed=int(0 < count < SAMPLES), solved=int(count > 0),
                                 all_correct=int(count == SAMPLES), correct=count, candidates=SAMPLES,
                                 varied=int(distinct > 1), valid=sum('error' not in t.response for t in turns))
    report = {'sha256': _sha256(checkpoint), 'panel': digest.hexdigest(), 'checks': integrity,
              'groups': stats, 'overall': sum(stats.values(), Counter())}
    with path.open('x') as stream:
        json.dump(report, stream, indent=2)
    print('REWARD', path, report['overall'], integrity, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--rounds', type=int, default=16)
    args = parser.parse_args()
    audit(args.lab, args.checkpoint, args.rounds)
