"""Adapt a frozen read-base or read-copy snapshot in a separate, resumable run.

lab=trained-models/waltzer-rd-20261218
uv run --locked python scripts/waltzer_assistant/adapt.py "$lab/read-base-s42-b3/snapshot-76000.pt" "$lab/assistant-32k" "$lab/adapt-read-base-76000" --until-step 1000
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import signal
from threading import Event
from time import perf_counter

from model_tokenizer import Tokenizer
import torch

from assess import evaluate
from routing import evaluate_catalogs, evaluate_routing, relevance_cases
from pretraining.knowledge import evaluate as score_choices
from pretraining.trial import _notify
from shared._checkpoint_io import atomic_save, lock_run
from shared.config import checkpoint_config
from shared.model import LanguageModel
from shared.precision import autocast, use_bf16
from tool_calling.batching import IGNORE_TARGET, TokenBatcher, _open_split
from tool_calling.prepare_data import _sha256, _write_json
from tool_calling.settings import ADAMW_OPTIONS, ToolSettings
from tool_calling.validation import token_losses


SETTINGS = ToolSettings(checkpoint_interval=500)
DEVICE = torch.device('cuda')


def inputs(snapshot, data, metadata, context_length):
    """Bind an isolated adaptation to one base checkpoint and one corpus."""
    raw = (data / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    path = data / 'tokenizer.json'
    digest = _sha256(path)
    tokenizer = Tokenizer.load(path)
    if not (digest == manifest['tokenizer_sha256'] == metadata['tokenizer_sha256']
            and tokenizer.vocab_size == metadata['vocab_size']):
        raise ValueError('Corpus and trial must use the identical tokenizer.')
    splits = manifest['splits']
    for name in ('train', 'validation', 'confirmation'):
        maximum = splits[name]['max_tokens']
        if type(maximum) is not int or not 2 <= maximum <= context_length + 1:
            raise ValueError(f'{name}: invalid max_tokens {maximum} for context {context_length}')

    # Bind local training files without scanning the training corpus on startup.
    train_files = []
    for path in (data / 'train.parquet', data / 'structured/train.jsonl'):
        stat = path.stat()
        train_files.append((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    identity = {
        'format': 'waltzer-assistant', 'version': 1, 'base_sha256': _sha256(snapshot),
        'manifest_sha256': sha256(raw).hexdigest(), 'tokenizer_sha256': digest,
        'train_files': train_files, 'settings': asdict(SETTINGS), 'adamw': ADAMW_OPTIONS,
    }
    return tokenizer, splits, identity


def load_assistant(snapshot: Path, data: Path, adapted: Path):
    """Load an isolated assistant and its sampling cursor for offline diagnostics."""
    metadata = torch.load(snapshot, map_location='meta', weights_only=True, mmap=True)['metadata']
    config = checkpoint_config(metadata['settings'])
    tokenizer, splits, identity = inputs(snapshot, data, metadata, config.context_length)
    state = torch.load(adapted / 'latest.pt', map_location='cpu', weights_only=True, mmap=True)
    if state['identity'] != identity or state['step'] <= 0:
        raise ValueError('Expected a trained assistant from this corpus and base snapshot')
    model = LanguageModel(metadata['vocab_size'], config)
    model.load_state_dict(state['model'])
    return model.cuda().eval(), tokenizer, splits, state['step'], state['batcher_rng']


def assess(model, tokenizer, data, output, splits, name, step, stop):
    """Write a complete assessment of a frozen update, once per split."""
    destination = output / f'{name}-{step}.json'
    if destination.exists() or stop.is_set():
        return
    parquet = data / f'{name}.parquet'
    structured = data / 'structured' / f'{name}.jsonl'
    stats = splits[name]
    if _sha256(parquet) != stats['sha256'] or _sha256(structured) != stats['structured_sha256']:
        raise ValueError(f'{name} files differ from the manifest.')
    with ExitStack() as stack:
        rows = _open_split(stack, parquet, stats, tokenizer, stop)
        if rows is None:
            return
        records = list(rows)
    print(f'{name} step={step} records={len(records)}', flush=True)
    with torch.inference_mode():
        cases = [json.loads(line) for line in structured.read_text().splitlines()]
        result = evaluate(model.eval(), tokenizer, records, cases, generate=step > 0)
        result['relevance'] = score_choices(model, tokenizer, relevance_cases(cases, name))
        if step > 0:
            result['routing'] = evaluate_routing(model, tokenizer, name)
            result['catalogs'] = evaluate_catalogs(model, tokenizer, cases)
    temporary = destination.with_suffix('.json.tmp')
    temporary.unlink(missing_ok=True)
    _write_json(temporary, result)
    temporary.replace(destination)


def update(model, optimizer, scaler, batch):
    """Retry the same interactions on overflow so all models see the same examples."""
    tokens, targets = batch
    supervised = targets != IGNORE_TARGET
    # Long, right-padded batches can exhaust the 2080 during backward. Split
    # by row, but normalize by the whole batch's label count, not each half's.
    rows = max(1, 3072 // tokens.size(1))
    count = supervised.sum()
    while True:
        total = torch.zeros((), device=tokens.device)
        for start in range(0, len(tokens), rows):
            chunk = slice(start, start + rows)
            inputs = tokens[chunk]
            keep = supervised[chunk]
            labels = targets[chunk][keep]
            with autocast():
                hidden = model.hidden(inputs)
                logits = model.scores(inputs, hidden, keep)
                loss = token_losses(logits.unsqueeze(0), labels.unsqueeze(0), 'sum') / count
            total.add_(loss.detach())
            scaler.scale(loss).backward()
            del hidden, logits, loss
        value = total.item()
        if not isfinite(value):
            raise FloatingPointError(f'Non-finite assistant loss: {value}')
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scale = scaler.get_scale()
        if scale <= 0:
            raise FloatingPointError('FP16 loss scale underflow.')
        if scale >= previous:
            return value
        print(f'FP16 overflow; retrying same batch at scale={scale}', flush=True)


def run(args, stop):
    """Train or evaluate a copy without touching the base or its optimizer."""
    data, output = args.data_dir, args.output_dir
    latest = output / 'latest.pt'
    base = torch.load(args.snapshot, map_location='cpu', weights_only=True, mmap=True)
    metadata = base['metadata']
    config = checkpoint_config(metadata['settings'])
    tokenizer, splits, identity = inputs(args.snapshot, data, metadata, config.context_length)
    state = None
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True, mmap=True)
        if state['identity'] != identity:
            raise ValueError('Assistant run inputs or settings changed; use a separate output directory.')
    elif args.confirmation or any(output.iterdir()):
        raise ValueError('Expected an assistant latest.pt or a fresh empty training directory.')
    step = state['step'] if state else 0
    if step > args.until_step or (args.confirmation and not step == args.until_step > 0):
        raise ValueError(f'Incompatible endpoint {args.until_step} for saved step {step}.')

    torch.manual_seed(SETTINGS.seed)
    model = LanguageModel(metadata['vocab_size'], config).to(DEVICE)
    model.load_state_dict((state or base)['model'], strict=True)
    del base
    if args.confirmation:
        assess(model, tokenizer, data, output, splits, 'confirmation', step, stop)
        return

    with ExitStack() as stack:
        rows = _open_split(stack, data / 'train.parquet', splits['train'], tokenizer, stop)
        if rows is None:
            return
        batcher = TokenBatcher(rows, SETTINGS.batch_size, SETTINGS.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS.learning_rate_for_update(1),
                                      **ADAMW_OPTIONS)
        scaler = torch.amp.GradScaler('cuda', enabled=not use_bf16())
        seconds = 0.0
        if state:
            optimizer.load_state_dict(state['optimizer'])
            if scaler.is_enabled() and state['scaler']:
                scaler.load_state_dict(state['scaler'])
            batcher.generator.set_state(state['batcher_rng'])
            seconds = state['training_seconds']
            del state

        def save():
            """Save only at completed update boundaries, including the sampler cursor."""
            atomic_save(latest, {
                'identity': identity, 'step': step, 'training_seconds': seconds,
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(), 'batcher_rng': batcher.generator.get_state(),
            })
            print(f'Saved step={step} training_seconds={seconds:.1f}', flush=True)

        if not latest.exists():
            save()
        if step == 0:
            assess(model, tokenizer, data, output, splits, 'validation', 0, stop)
        model.train()
        saved = step
        watchdog = os.getenv('WATCHDOG_USEC')
        while step < args.until_step and not stop.is_set():
            started = perf_counter()
            optimizer.param_groups[0]['lr'] = SETTINGS.learning_rate_for_update(step + 1)
            loss = update(model, optimizer, scaler, batcher.next_batch(DEVICE))
            seconds += perf_counter() - started
            step += 1
            if watchdog:
                _notify(f'WATCHDOG=1\nSTATUS=assistant {args.snapshot.parent.name} {step}/{args.until_step} loss={loss:.4f}')
            if step % 100 == 0:
                print(f'step={step} loss={loss:.4f} training_seconds={seconds:.1f}', flush=True)
            if step % SETTINGS.checkpoint_interval == 0:
                save()
                saved = step
        if step != saved:
            save()
    del optimizer, scaler, batcher
    if step == args.until_step and step:
        assess(model, tokenizer, data, output, splits, 'validation', step, stop)


def main():
    """Require an explicit research endpoint and cooperate with service shutdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--until-step', required=True, type=int)
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args()
    stop = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    if not args.confirmation:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    with lock_run(args.output_dir):
        run(args, stop)


if __name__ == '__main__':
    main()
