"""Train one bounded research copy. A plan step is one successful AdamW update.

uv run --locked python scripts/waltzer_assistant/posttrain.py "$lab" warm --steps 4000
uv run --locked python scripts/waltzer_assistant/posttrain.py "$lab" reason --steps 16000 \
    --parent "$lab/warm/step-4000.pt"

Increase --steps to continue in the same directory, with the same parent and plan.
"""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from time import monotonic

import torch
from shared._checkpoint_io import atomic_save, lock_run
from shared.precision import use_bf16
from tool_calling.batching import Record, pack_batch
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS, ToolSettings
from tool_calling.tool_base import ToolBase
from tool_calling.training import _backward, _base_model


def _update(model, optimizer, scaler, rows, device, objective=None):
    """Retry an overflowing FP16 update with the exact same conversations."""
    inputs, targets = pack_batch(rows, device)
    retries = 0
    while True:
        prior = scaler.get_scale()
        if objective is None:
            _, loss = _backward(model, scaler, inputs, targets)
        else:
            loss = objective.backward(model, scaler, inputs, targets)
        if not isfinite(loss):
            raise FloatingPointError('Non-finite assistant loss')
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scale = scaler.get_scale()
        if scale <= 0:
            raise FloatingPointError('FP16 loss scale underflow')
        if scale >= prior:
            return loss, retries
        retries += 1


def _state(path):
    """Leave unused checkpoint arrays on disk while restoring the CUDA state."""
    return torch.load(path, map_location='cpu', mmap=True, weights_only=True)


def train(lab, name, steps, parent, run, rate, save_every):
    """Resume at the next plan byte or fork an immutable parent, never its data cursor."""
    base = ToolBase.load(lab / 'base')
    plan = lab / f'{name}.jsonl'
    info = json.loads(plan.with_suffix('.json').read_bytes())
    if _sha256(plan) != info['sha256'] or base.tokenizer_sha256 != info['tokenizer']:
        raise ValueError('Plan or tokenizer changed')
    if not 0 < steps <= sum(x['updates'] for x in info['counts'].values()):
        raise ValueError('Request a positive number of steps within the prepared plan')

    def batches(position, _model):
        """Read one ordinary supervised update at a time; the cursor is the next byte."""
        with plan.open('rb') as stream:
            stream.seek(position)
            while line := stream.readline():
                family, batch = json.loads(line)
                yield stream.tell(), family, batch, None

    train_batches(base, steps, parent, run, rate, save_every, {'plan': info['sha256']}, batches)


def train_batches(base, steps, parent, run, rate, save_every, source, batches, evaluate=None, *,
                  stop=None, batch_size=ToolSettings.batch_size):
    """Give each draw the current policy. Save its next cursor only after a successful update."""
    settings = ToolSettings(learning_rate=rate, batch_size=batch_size)
    identity = {**source, 'base': _sha256(base.directory / 'model.safetensors'), 'tokenizer': base.tokenizer_sha256,
                'parent': _sha256(parent) if parent else None, 'rate': rate,
                'adamw': ADAMW_OPTIONS, 'warmup': settings.warmup_steps, 'batch': settings.batch_size}
    if stop is not None and stop.is_set():
        return
    device = torch.device('cuda', torch.cuda.current_device())
    torch.manual_seed(settings.seed)
    model = _base_model(base, device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, **ADAMW_OPTIONS)
    scaler = torch.amp.GradScaler('cuda', enabled=not use_bf16())
    step = total = position = skips = 0
    seconds = 0.
    latest = run / 'latest.pt'
    if latest.exists() or parent:
        state = _state(latest if latest.exists() else parent)
        if state['identity']['base'] != identity['base'] or state['identity']['tokenizer'] != identity['tokenizer']:
            raise ValueError('Checkpoint and base do not match')
        if latest.exists():
            if state['identity'] != identity:
                raise ValueError('Use a separate directory for changed inputs')
            step, position = state['step'], state['position']
            skips, seconds = state['skips'], state['seconds']
        total = state['total']
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.cuda.set_rng_state(state['cuda_random'], device)
        del state
    if step and (step == steps or step % save_every == 0):
        # Repair a missed publication before a later update can replace its only copy.
        target = run / f'step-{step}.pt'
        if not target.exists():
            target.hardlink_to(latest)
        elif not target.samefile(latest):
            raise ValueError(f'Conflicting snapshot: {target}')
    if step == steps:
        print(f'Already at {step} updates in {run}')
        return
    if step > steps:
        raise ValueError(f'Already beyond {steps} updates in {run}')
    print('Training', run, torch.cuda.get_device_name(), 'from', step, 'total', total, 'identity', identity, flush=True)
    def save_latest():
        """Keep the model, optimizer and next draw together, even on an off-interval pause."""
        atomic_save(latest, {'identity': identity, 'step': step, 'total': total, 'position': position,
                             'skips': skips, 'seconds': seconds, 'model': model.state_dict(),
                             'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                             'cuda_random': torch.cuda.get_rng_state(device)})

    saved = step
    stream = batches(position, model)
    with (run / 'progress.jsonl').open('a') as log:
        if evaluate and not step and not (stop is not None and stop.is_set()):
            initial = {'step': 0, 'total': total, **evaluate(model)}
            print(json.dumps(initial), file=log, flush=True)
            print(run.name, initial, flush=True)
        losses = defaultdict(list)
        details = defaultdict(list)
        start = monotonic()
        while step < steps:
            # A request can arrive during validation or publication, not just during AdamW.
            if stop is not None and stop.is_set():
                if step != saved:
                    seconds += monotonic() - start
                    save_latest()
                print('PAUSED', run, 'at', step, 'updates', flush=True)
                return
            next_position, family, batch, objective = next(stream)
            rows = [Record(torch.tensor(x['tokens']), torch.tensor(x['loss_mask']), family) for x in batch]
            if len(rows) != settings.batch_size or any(len(r.tokens) > base.config.context_length + 1 for r in rows):
                raise ValueError('Plan violates batch size or context limit')
            lr = settings.learning_rate_for_update(total + 1)
            optimizer.param_groups[0]['lr'] = lr
            loss, retry = _update(model, optimizer, scaler, rows, device, objective)
            if objective is not None:
                for key, value in objective.metrics.items():
                    details[key].append(value)
            position = next_position
            losses[family].append(loss)
            step += 1
            total += 1
            skips += retry
            save = step % 500 == 0 or step % save_every == 0 or step == steps
            if step % 100 == 0 or save or step == 1:
                elapsed = monotonic() - start
                seconds += elapsed
                count = sum(map(len, losses.values()))
                average = {k: round(sum(v) / len(v), 5) for k, v in losses.items()}
                point = {'step': step, 'total': total, 'lr': lr, 'retries': skips, 'seconds': round(seconds, 3),
                             'ms': round(1000 * elapsed / count, 1), 'peak_mib': torch.cuda.max_memory_allocated() // 2**20,
                             'reserved_mib': torch.cuda.max_memory_reserved(device) // 2**20,
                             'free_mib': torch.cuda.mem_get_info(device)[0] // 2**20,
                             'mean_loss': round(sum(map(sum, losses.values())) / count, 5), 'loss': average}
                point.update({k: sum(v) / len(v) for k, v in details.items()})
                if evaluate and save and not (stop is not None and stop.is_set()):
                    point.update(evaluate(model))
                print(json.dumps(point), file=log, flush=True)
                print(run.name, step, point, flush=True)
                losses.clear()
                details.clear()
                start = monotonic()
            if save:
                save_latest()
                saved = step
                if step % save_every == 0 or step == steps:
                    (run / f'step-{step}.pt').hardlink_to(latest)
    print('FINISHED', run, step, 'updates; total', total, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('plan')
    parser.add_argument('--steps', required=True, type=int)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--run')
    parser.add_argument('--rate', type=float, default=ToolSettings().learning_rate)
    parser.add_argument('--save-every', type=int, default=2000)
    args = parser.parse_args()
    directory = args.lab / (args.run or args.plan)
    directory.mkdir(exist_ok=True)
    with lock_run(directory):
        train(args.lab, args.plan, args.steps, args.parent, directory, args.rate, args.save_every)
