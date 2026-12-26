"""Compare new supervised lessons alone and with on-policy leave-one-out rewards.

uv run --locked python scripts/waltzer_assistant/cf_policy.py "$checkpoint" control --steps 500
uv run --locked python scripts/waltzer_assistant/cf_policy.py "$checkpoint" actor --steps 500 --rloo
"""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from time import monotonic

import torch
from cf_plan import completion, operation, prefix
from cf_rewards import SAMPLES, draw, sample
from rollouts import outcome
from shared._checkpoint_io import atomic_save, lock_run
from shared.precision import autocast, use_bf16
from tool_calling.batching import IGNORE_TARGET, Record, pack_batch
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS, MICROBATCH_TOKENS
from tool_calling.tool_base import load_assistant
from tool_calling.training import _backward
from tool_calling.turn import mask_runtime_tokens
from torch.nn import functional as F

RATE = 2e-6
WEIGHT = .5


def _record(prompt, output):
    """Train only on the sampled continuation, including its actual stopping token."""
    return Record(torch.tensor(prompt + output), torch.tensor([False] * len(prompt) + [True] * len(output)), 'policy')


def _experience(model, tokenizer, cases, rloo, planned):
    """Collect once per optimizer update. A retry must use the very same sample."""
    policy = []
    stats = Counter()
    if rloo:
        prompts, groups = sample(model, tokenizer, cases)
        for case, prompt, turns in zip(cases, prompts, groups, strict=True):
            rewards = [int(outcome(case, turn)) for turn in turns]
            wins = sum(rewards)
            stats.update(prompts=1, candidates=SAMPLES, correct=wins, solved=int(wins > 0),
                         sampled_tokens=sum(len(t.tokens) for t in turns),
                         invalid=sum('error' in t.response for t in turns))
            if wins in (0, SAMPLES):
                continue  # Every advantage is zero. Don't spend memory on these trajectories.
            stats['mixed'] += 1
            for turn, reward in zip(turns, rewards, strict=True):
                baseline = (wins - reward) / (SAMPLES - 1)
                policy.append((_record(prompt, turn.tokens), reward - baseline))
    else:
        prompts = [prefix(tokenizer, case) for case in cases]
    # Identical new supervised examples anchor the two policies, including all-wrong groups.
    anchors = []
    for prompt, case in zip(prompts, cases, strict=True):
        label = operation(tokenizer, case) if planned else []
        anchors.append(_record(prompt, label + completion(tokenizer, case['target'])))
    return anchors, policy, stats


def _reinforce(model, tokenizer, scaler, policy, denominator, device):
    """Weight the sum of log probabilities of the whole trajectory, not its mean token loss."""
    if not policy:
        return 0.
    records, weights = zip(*policy, strict=True)
    inputs, targets = pack_batch(records, device)
    advantages = torch.tensor(weights, device=device)
    rows = max(1, MICROBATCH_TOKENS // inputs.size(1))
    total = torch.zeros((), device=device)
    for start in range(0, len(records), rows):
        part = slice(start, start + rows)
        x, y = inputs[part], targets[part]
        selected = (y != IGNORE_TARGET).nonzero(as_tuple=True)
        with autocast():
            # Recompute under the policy that sampled each token, including its copy mass
            # and runtime mask. No truncation, temperature change or second policy epoch.
            logits = model.scores(x, model.hidden(x), selected)
            mask_runtime_tokens(logits, tokenizer.control_token_ids)
            nll = F.cross_entropy(logits, y[selected], reduction='none')
            loss = (nll * advantages[part][selected[0]]).sum() / denominator
        scaler.scale(WEIGHT * loss).backward()
        total += loss.detach()
    return total.item()


def _update(model, tokenizer, optimizer, scaler, anchors, policy, device):
    """Clip the combined gradient once. Overflow cannot change which trajectories won."""
    inputs, targets = pack_batch(anchors, device)
    retries = 0
    while True:
        scale = scaler.get_scale()
        _, sft = _backward(model, scaler, inputs, targets)
        rl = _reinforce(model, tokenizer, scaler, policy, len(anchors) * SAMPLES, device)
        if not isfinite(sft) or not isfinite(rl):
            raise FloatingPointError('Non-finite policy objective')
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() >= scale:
            return sft, rl, retries
        if scaler.get_scale() <= 0:
            raise FloatingPointError('FP16 scale underflow')
        retries += 1


def train(checkpoint, run, steps, rloo, planned):
    """Restart AdamW at the frozen parent. Save the sampler RNG with every recovery point."""
    lab = checkpoint.parents[1]
    if checkpoint.name == 'latest.pt' or steps < 1:
        raise ValueError('Use a frozen parent and a positive update count')
    parent = _sha256(checkpoint)
    if rloo:
        audit = lab / 'reports' / f'reward-{checkpoint.parent.name}-{checkpoint.stem}.json'
        evidence = json.loads(audit.read_bytes())
        if evidence['sha256'] != parent or not evidence['overall'].get('mixed'):
            raise ValueError('Audit this checkpoint and check for mixed rewards before training')
    torch.manual_seed(442)
    model, tokenizer = load_assistant(lab, checkpoint)
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, **ADAMW_OPTIONS)
    scaler = torch.amp.GradScaler('cuda', enabled=not use_bf16(), init_scale=2048.)
    identity = {'parent': parent, 'base': _sha256(lab / 'base/model.safetensors'),
                'tokenizer': _sha256(lab / 'base/tokenizer.json'), 'rate': RATE, 'rloo': rloo,
                'weight': WEIGHT if rloo else 0., 'samples': SAMPLES, 'planned': planned,
                'curriculum': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                               ('cf_logic', 'cf_tools', 'cf_evidence', 'cf_services', 'cf_semantics', 'cf_rewards')}}
    latest = run / 'latest.pt'
    step, seconds = 0, 0.
    totals = Counter()
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True, mmap=True)
        if state['identity'] != identity:
            raise ValueError('Resume requires the same parent, recipes and objective')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.cuda.set_rng_state(state['cuda_random'], device)
        step, seconds = state['step'], state['seconds']
        totals.update(state['totals'])
        del state
    if step >= steps:
        raise ValueError(f'Already at {step} steps')
    with (run / 'progress.jsonl').open('a') as log:
        start = monotonic()
        while step < steps:
            family, cases = draw(step)
            # Evaluation mode leaves autograd active and the sampled and differentiated policy identical.
            anchors, policy, stats = _experience(model, tokenizer, cases, rloo, planned)
            sft, rl, retries = _update(model, tokenizer, optimizer, scaler, anchors, policy, device)
            totals.update(stats)
            totals['retries'] += retries
            step += 1
            if step == 1 or step % 50 == 0 or step == steps:
                seconds += monotonic() - start
                point = {'step': step, 'seconds': round(seconds, 2), 'domain': family, 'last_sft': sft,
                         'last_rl': rl, 'peak_mib': torch.cuda.max_memory_allocated() // 2**20, **totals}
                print(json.dumps(point), file=log, flush=True)
                print(run.name, step, point, flush=True)
                start = monotonic()
            if step % 250 == 0 or step == steps:
                atomic_save(latest, {'identity': identity, 'step': step, 'seconds': seconds,
                                     'totals': dict(totals), 'model': model.state_dict(),
                                     'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                                     'cuda_random': torch.cuda.get_rng_state(device)})
                (run / f'step-{step}.pt').hardlink_to(latest)
    print('FINISHED', run, step, 'updates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('run')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--rloo', action='store_true')
    parser.add_argument('--direct', action='store_true', help='Use direct rather than planning labels in both arms')
    args = parser.parse_args()
    directory = args.checkpoint.parents[1] / args.run
    directory.mkdir(exist_ok=True)
    with lock_run(directory):
        train(args.checkpoint, directory, args.steps, args.rloo, not args.direct)
