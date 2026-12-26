"""Compare imitation of strict winners with the same updates plus offline DPO.

uv run --locked python scripts/waltzer_assistant/focus_preference.py "$parent" focus-wins --epochs 1
uv run --locked python scripts/waltzer_assistant/focus_preference.py "$parent" focus-dpo --epochs 1 --dpo
uv run --locked python scripts/waltzer_assistant/focus_preference.py "$parent" focus-opening --epochs 1 --dpo opening
Each epoch saves a frozen checkpoint. Use a new run name to change the objective.
"""

import argparse
import json
from itertools import batched
from math import isfinite
from pathlib import Path
from random import Random
from time import monotonic

import torch
from cf_policy import _record
from focus_panel import held_out
from focus_plan import replay
from posttrain import _state, _update
from shared._checkpoint_io import atomic_save, lock_run
from shared.precision import autocast, use_bf16
from tool_calling.batching import IGNORE_TARGET, Record, pack_batch
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS, MICROBATCH_TOKENS
from tool_calling.tool_base import load_assistant
from tool_calling.turn import mask_runtime_tokens
from torch.nn import functional as F

BETA = 0.1
RATE = 3e-6


def _pack(pairs, device, include_losers):
    """Place all chosen turns first, then the aligned rejected turns if needed."""
    fields = ('chosen', 'rejected') if include_losers else ('chosen',)
    records = [_record(pair['prompt'], pair[k]) for k in fields for pair in pairs]
    inputs, targets = pack_batch(records, device)
    if inputs.numel() > MICROBATCH_TOKENS:
        raise ValueError('Preference batch exceeds the local token budget')
    return inputs, targets


def _scores(model, tokenizer, inputs, targets, batch, objective):
    """Score every winner token, but restrict the preference to the requested decision."""
    active = targets != IGNORE_TARGET
    rows, cols = active.nonzero(as_tuple=True)
    labels = targets[rows, cols]
    with autocast():
        logits = model.scores(inputs, model.hidden(inputs), (rows, cols))
        mask_runtime_tokens(logits, tokenizer.control_token_ids)
        losses = F.cross_entropy(logits, labels, reduction='none')
    logp = torch.zeros(len(inputs), device=inputs.device).scatter_add_(0, rows, -losses.float())
    positive = -logp[:len(batch)].sum() / active[:len(batch)].sum()
    if objective == 'turn':
        return positive, logp[:len(batch)] - logp[len(batch):]
    if objective == 'opening':
        # Prompts match, so the normalizer cancels. No rejected suffix needs a forward pass.
        lengths = active.sum(1)
        first = lengths.cumsum(0) - lengths
        rejected = torch.tensor([pair['rejected'][0] for pair in batch], device=inputs.device)
        return positive, logits[first, labels[first]].float() - logits[first, rejected].float()
    return positive, None


@torch.no_grad()
def _reference(model, tokenizer, batches, device, objective):
    """Cache frozen log-odds, not another copy of the reference model on the 2080."""
    odds = []
    for batch in batches:
        inputs, targets = _pack(batch, device, objective == 'turn')
        _, margin = _scores(model, tokenizer, inputs, targets, batch, objective)
        odds.append(margin)
    if not torch.isfinite(torch.cat(odds)).all():
        raise FloatingPointError('Non-finite reference log-odds')
    return odds


def _preference_step(model, tokenizer, optimizer, scaler, batch, reference, device, objective):
    """Anchor all arms on identical winners. Add DPO only to the treatments."""
    x, y = _pack(batch, device, objective == 'turn')
    retries = 0
    while True:
        positive, odds = _scores(model, tokenizer, x, y, batch, objective)
        loss = positive
        if reference is not None:
            loss = positive - F.logsigmoid(BETA * (odds - reference)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite preference objective')
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() >= scale:
            return float(positive.detach()), float((loss - positive).detach()), retries
        if scaler.get_scale() <= 0:
            raise FloatingPointError('FP16 scale underflow')
        retries += 1


def train(checkpoint, run, epochs, dpo):
    """Use one matched rehearsal update per pair batch. Resume from the last whole epoch."""
    lab = checkpoint.parents[1]
    path = lab / 'focus-pairs.jsonl'
    report = json.loads(path.with_suffix('.json').read_bytes())
    if (checkpoint.name == 'latest.pt' or epochs < 1 or _sha256(checkpoint) != report['parent']
            or _sha256(path) != report['sha256']):
        raise ValueError('Use the frozen rollout parent, original pairs and a positive epoch count')
    with path.open() as stream:
        pairs = list(map(json.loads, stream))
    if not pairs or len(pairs) != report['total']['preferences']:
        raise ValueError('No complete set of strict wins')
    Random(43).shuffle(pairs)
    batches = list(batched(pairs, 6))
    held = held_out(lab)
    torch.manual_seed(43)
    model, tokenizer = load_assistant(lab, checkpoint)
    device = next(model.parameters()).device
    started = monotonic()
    reference = _reference(model, tokenizer, batches, device, dpo) if dpo else [None] * len(batches)
    setup = monotonic() - started
    # Start both small optimizers afresh, so the only treatment is the relative likelihood term.
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, **ADAMW_OPTIONS)
    scaler = torch.amp.GradScaler('cuda', enabled=not use_bf16(), init_scale=2048.)
    latest = run / 'latest.pt'
    parent = _state(checkpoint)
    total = parent['total']
    identity = {'parent': report['parent'], 'pairs': report['sha256'], 'tokenizer': parent['identity']['tokenizer'],
                'base': parent['identity']['base'], 'review': _sha256(lab / 'route-shuffle.jsonl'),
                'rate': RATE, 'beta': BETA if dpo else 0., 'batch': 6, 'adamw': ADAMW_OPTIONS}
    if dpo == 'opening':
        identity['opening_only'] = True
    del parent
    first, seconds, retries = 0, 0., 0
    if latest.exists():
        state = _state(latest)
        if state['identity'] != identity:
            raise ValueError('Changed preference run')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.cuda.set_rng_state(state['cuda_random'], device)
        first, seconds, retries = state['epoch'], state['seconds'], state['skips']
        del state
    if epochs <= first or 1920 + epochs * len(batches) > 6000:
        raise ValueError('Request additional epochs within the available rehearsal plan')
    review = replay(lab, tokenizer, held, 'route-shuffle', 1920 + first * len(batches), (epochs - first) * len(batches))
    with (run / 'progress.jsonl').open('a') as log:
        for epoch in range(first + 1, epochs + 1):
            order = list(range(len(batches)))
            Random(121 + epoch).shuffle(order)
            start = monotonic()
            policy_loss = anchor_loss = replay_loss = 0.
            for idx in order:
                positive, preference, skipped = _preference_step(
                    model, tokenizer, optimizer, scaler, batches[idx], reference[idx], device, dpo)
                retries += skipped
                anchor_loss += positive
                policy_loss += preference
                name, rows = next(review)
                records = [Record(torch.tensor(row['tokens']), torch.tensor(row['loss_mask']), name) for row in rows]
                value, skipped = _update(model, optimizer, scaler, records, device)
                replay_loss += value
                retries += skipped
            seconds += monotonic() - start
            step = epoch * len(order) * 2
            if not isfinite(policy_loss + anchor_loss + replay_loss):
                raise FloatingPointError('Non-finite epoch')
            point = {'step': step, 'total': total + step, 'epoch': epoch, 'pairs': len(pairs), 'seconds': seconds,
                     'reference_seconds': setup, 'retries': retries, 'winner_loss': anchor_loss / len(order),
                     'preference_loss': policy_loss / len(order), 'review_loss': replay_loss / len(order),
                     'peak_mib': torch.cuda.max_memory_allocated() // 2**20}
            atomic_save(latest, {'identity': identity, 'epoch': epoch, 'step': step, 'total': total + step,
                                 'seconds': seconds, 'skips': retries, 'model': model.state_dict(),
                                 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                                 'cuda_random': torch.cuda.get_rng_state(device)})
            (run / f'step-{step}.pt').hardlink_to(latest)
            print(json.dumps(point), file=log, flush=True)
            print('PREFERENCE', run.name, point, flush=True)
    print('FINISHED', run, step, 'updates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('run')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--dpo', choices=('turn', 'opening'), nargs='?', const='turn')
    args = parser.parse_args()
    directory = args.checkpoint.parents[1] / args.run
    directory.mkdir(exist_ok=True)
    with lock_run(directory):
        train(args.checkpoint, directory, args.epochs, args.dpo)
