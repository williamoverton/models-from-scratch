"""Compare ordinary and problem-heavy pretraining from one frozen phrase-read snapshot."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import torch

from pretraining.config import PretrainSettings
from pretraining.draft import build_model
from pretraining.pretrain_checkpoint import make_metadata
from pretraining.pretrain_citations import WikipediaCitationFilter
from pretraining.pretrain_mix import MIX, MIX_COUNTS, SOURCES, source_updates
from pretraining.pretrain_packs import ShuffledRows, inspect_bundle
from pretraining.pretraining import _TrainingGraph, _learning_rate, _validate
from pretraining.trial import MODELS, ROOT, _notify, _paths
from tool_calling.prepare_data import _sha256


START = 42000
BASE = ROOT / 'hierarchy-phrase-read-s42-b3' / 'snapshot-42000.pt'
ORIGINAL = PretrainSettings(model=MODELS['hierarchy-phrase-read'], seed=42, batch_size=3)
CONDITIONS = ('control', 'problems')
RECEIVERS = {'fineweb': ('qa',), 'youtube': ('primeintellect_math', 'swallow_math')}


def row_plan(metadata, start, steps, condition):
    """Yield (source, zero-based shuffled batch index) for each successful update."""
    if steps <= 0 or steps % 1000 or condition not in CONDITIONS:
        raise ValueError('Choose control or problems and a positive multiple of 1000 steps.')
    regular = source_updates(metadata, start)
    if regular is None or metadata['mix'] != MIX or len(MIX) != 1000:
        raise ValueError('Expected the current 1000-update schedule and a valid cursor.')
    # Reserve the whole ordinary interval, even for receivers used early in the trial.
    extra = source_updates(metadata, start + steps)
    seen = Counter()
    for step in range(start, start + steps):
        source = MIX[(step - metadata['mix_start_step']) % len(MIX)]
        index = regular[source]
        regular[source] += 1  # Skip the donor batch even when replacing it.
        if condition == 'problems' and source in RECEIVERS:
            # Each crossing of a whole slot gives one replacement, 100 per donor per cycle.
            count = MIX_COUNTS[source]
            before = seen[source] * 100 // count
            seen[source] += 1
            if seen[source] * 100 // count > before:
                choices = RECEIVERS[source]
                source = choices[before % len(choices)]
                index = extra[source]
                extra[source] += 1
        yield source, index


def train(model, bundle, train_splits, config, plan, condition, steps):
    """Replay the normal joint objective with a new optimizer and pilot-local LR clock."""
    device = torch.device('cuda')
    samplers = {name: ShuffledRows(len(train_splits[name]), config.seed, i)
                for i, name in enumerate(SOURCES)}
    citations = WikipediaCitationFilter(bundle.tokenizer)
    eod = bundle.tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.pretrain_peak_lr, fused=True)
    scaler = torch.amp.GradScaler('cuda')
    scale = scaler.get_scale()
    graph = None
    counts = Counter()
    digest = sha256()
    overflows = 0
    loss_sum = 0.0
    model.train()
    started = perf_counter()
    for step, (source, index) in enumerate(plan, 1):
        rows = samplers[source].take(index * config.batch_size, config.batch_size)
        batch = train_splits[source].batch(rows, device, citations if source == 'wikipedia' else None)
        tokens = step * config.batch_size * config.model.context_length
        optimizer.param_groups[0]['lr'] = _learning_rate(config, tokens)
        if graph is None:
            graph = _TrainingGraph(model, batch, scaler, eod=eod)
        while True:
            loss = graph(batch).item()
            if not isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at update {step} ({source}).')
            scaler.step(optimizer)
            scaler.update()
            previous, scale = scale, scaler.get_scale()
            if scale <= 0 or not isfinite(scale):
                raise FloatingPointError(f'Invalid FP16 scale at update {step}.')
            if scale >= previous:
                break
            overflows += 1  # Retry this exact batch and LR before advancing the plan.
        counts[source] += 1
        loss_sum += loss
        digest.update(f'{source}:{index}:{rows.tolist()}\n'.encode())
        if step % 100 == 0:
            status = f'mix {condition} {step}/{steps} loss={loss:.4f} skips={overflows}'
            _notify(f'WATCHDOG=1\nSTATUS={status}')
            print(status, flush=True)
    return dict(training_seconds=perf_counter() - started, overflow_skips=overflows,
                mean_next_token_loss=loss_sum / steps, source_counts=dict(counts),
                row_plan_sha256=digest.hexdigest())


def run(snapshot, condition, steps, directory):
    """Validate the original trial identity, then save scoring weights, not resume state."""
    started = perf_counter()
    if snapshot.resolve() != BASE.resolve():
        raise ValueError(f'Expected {BASE}.')
    stop = Event()
    bundle = inspect_bundle(**_paths(), stop_event=stop, context_length=800)
    base = torch.load(snapshot, map_location='cpu', weights_only=True, mmap=True)
    metadata = base['metadata']
    if (base['kind'] != 'latest' or base['progress']['step'] != START
            or bundle.tokenizer.vocab_size != 32768 or ORIGINAL.model.context_length != 800
            or metadata != make_metadata(ORIGINAL, bundle)):
        raise ValueError('Expected the original 42K trial, schedule, packs and tokenizer.')
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in base['model'].values()):
        raise ValueError('Expected FP32 weights.')
    snapshot_sha = _sha256(snapshot)
    tokens = ORIGINAL.batch_size * ORIGINAL.model.context_length
    config = replace(ORIGINAL, pretrain_peak_lr=1e-4, pretrain_final_lr=3e-5,
                     pretrain_warmup_tokens=100 * tokens, pretrain_decay_end_tokens=steps * tokens)
    splits = bundle.open_training(stop, verify_shards=False)
    torch.manual_seed(config.seed)
    model = build_model(bundle.tokenizer.vocab_size, config.model, pass_conditioning=False).cuda()
    model.load_state_dict(base['model'], strict=True)
    del base
    plan = row_plan(metadata, START, steps, condition)
    stats = train(model, bundle, splits.train, config, plan, condition, steps)
    # Always measure the same 60 validation rows per source, with the original weights.
    losses, _ = _validate(model, splits.validation, config, torch.device('cuda'), stop, lambda: 0.0)
    weighted_loss = sum(losses[s] * n for s, n in MIX_COUNTS.items()) / len(MIX)
    end = START + steps
    identity = {key: metadata[key] for key in ('manifest_sha256', 'tokenizer_sha256', 'vocab_size')}
    provenance = dict(snapshot=str(snapshot), snapshot_sha256=snapshot_sha, condition=condition,
                      seed=config.seed, batch_size=config.batch_size, context_length=config.model.context_length,
                      start_step=START, steps=steps, end_step=end, sources=SOURCES,
                      start_source_updates=source_updates(metadata, START), optimizer='fresh fused AdamW',
                      lr_schedule='linear warmup then cosine', warmup_steps=config.pretrain_warmup_tokens // tokens,
                      peak_lr=config.pretrain_peak_lr, final_lr=config.pretrain_final_lr,
                      validation_by_source=losses, validation_loss=weighted_loss,
                      runtime_seconds=perf_counter() - started, **identity, **stats)
    output = directory / f'snapshot-{end}.pt'
    torch.save({'kind': 'waltzer-mix-probe', 'progress': {'step': end}, 'model': model.state_dict(),
                'metadata': dict(settings=config.model.to_mapping(), provenance=provenance, **identity)}, output)
    report = dict(**provenance, output_sha256=_sha256(output))
    (directory / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    """Publish a complete pilot only into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('condition', choices=CONDITIONS)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 1000:
        parser.error('--steps must be a positive multiple of 1000')
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        run(args.snapshot, args.condition, args.steps, directory)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        directory.rename(output)


if __name__ == '__main__':
    main()
