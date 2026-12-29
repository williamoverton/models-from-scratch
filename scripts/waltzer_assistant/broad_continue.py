"""Continue a frozen assistant on a fresh shuffle of the broad conversation and reasoning pools.

uv run --locked python scripts/waltzer_assistant/broad_continue.py ROOT POOLS PARENT RUN --steps 4000
"""

import argparse
import json
import signal
import sys
from collections import Counter
from math import isfinite
from pathlib import Path
from random import Random
from threading import Event

import posttrain
from conversation_pack import normalized
from model_tokenizer import Tokenizer
from overnight_loss import Objective, assess
from overnight_pack import CHAT, LAB, _reserved_digest, held_out
from overnight_train import BATCH, load_course
from shared._checkpoint_io import lock_run
from tool_calling.prepare_data import _sha256

# Counts are updates per shuffled block. Each source retains its original target mask.
MIX = {'smol': 5, 'wildchat': 2, 'oasst2': 1, 'simple': 1, 'reading': 3,
       'format': 2, 'reasoning': 2, 'logic': 1, 'tools': 2, 'fields': 1}


def _reserved(tokens, tokenizer, excluded):
    """Check every user message, including earlier requests that are only context."""
    user, assistant = (tokenizer.control_token_ids[key] for key in ('<USER>', '<ASSISTANT>'))
    for i, token in enumerate(tokens):
        if token == user:
            end = tokens.index(assistant, i + 1)
            if normalized(tokenizer.decode(tokens[i + 1:end])) in excluded:
                return True
    return False


def _batches(pools, tokenizer, excluded, seed, cursor):
    """Resume the source schedule and per-pool row offsets, including any reserved rows passed over."""
    slots = list(Counter(MIX).elements())
    offsets = Counter(cursor['offsets'] if cursor else {})
    step = cursor['step'] if cursor else 0
    for source, pool in pools.items():
        Random(f'{seed}:{source}').shuffle(pool.indices)
    block, start = divmod(step, len(slots))
    while True:
        order = slots.copy()
        Random(seed + block).shuffle(order)
        for source in order[start:]:
            pool = pools[source]
            rows = []
            while len(rows) < BATCH:
                index = pool.indices[offsets[source] % len(pool.indices)]
                offsets[source] += 1
                row = pool.table.slice(index, 1).to_pylist()[0]
                if not _reserved(row['tokens'], tokenizer, excluded):
                    rows.append(row)
            step += 1
            yield {'step': step, 'offsets': dict(offsets)}, source, rows, Objective(
                rows, tokenizer, source in CHAT, 'ordinary')
        block += 1
        start = 0


def train(args, stop):
    """Restore the parent's optimizer and weights, but start our own protected data stream."""
    lab = args.root / LAB
    run = lab / args.run
    if (not args.parent.match('step-*.pt') or args.parent.resolve().parents[1] != lab.resolve()
            or run.resolve().parent != lab.resolve() or run.is_symlink() or run.resolve() == args.parent.parent.resolve()):
        raise ValueError('Use a frozen parent and a separate direct child of the assistant lab')
    base, pools, _ = load_course(args.root, args.pools, MIX)
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    excluded = set()
    for panel in args.exclude:
        reserved, _ = held_out(args.root, panel)
        excluded.update(reserved)
    probe = args.pools / 'followups.jsonl'
    with probe.open('rb') as stream:
        examples = list(map(json.loads, stream))
    identity = {'mix': MIX, 'seed': args.seed, 'probe': _sha256(probe),
                'excluded': _reserved_digest(excluded),
                'pools': {key: pool.sha256 for key, pool in pools.items()},
                'code': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                         ('broad_continue', 'overnight_train', 'overnight_loss', 'overnight_pack',
                          'posttrain', 'smol_chat', 'open_trace_train')}}
    run.mkdir(exist_ok=True)
    with lock_run(run):
        latest = run / 'latest.pt'
        if not latest.exists() and any(p.name != 'progress.jsonl' for p in run.iterdir()):
            raise ValueError('Refusing to overwrite an existing run')
        posttrain.train_batches(base, args.steps, args.parent, run, args.rate, args.save_every, identity,
                                lambda pos, _: _batches(pools, tokenizer, excluded, args.seed, pos),
                                lambda model: assess(model, examples, tokenizer), stop=stop, batch_size=BATCH)
        if latest.exists():
            state = posttrain._state(latest)
            target = run / f"step-{state['step']}.pt"
            if not target.exists():
                target.hardlink_to(latest)
            print('SNAPSHOT', target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('pools', type=Path)
    parser.add_argument('parent', type=Path)
    parser.add_argument('run')
    parser.add_argument('--exclude', action='append', type=Path, default=[], help='Additional dev/confirm panel directory')
    parser.add_argument('--seed', type=int, default=291229)
    parser.add_argument('--rate', type=float, default=2e-6)
    parser.add_argument('--steps', type=int, default=sys.maxsize)
    parser.add_argument('--save-every', type=int, default=2000)
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1 or not isfinite(args.rate) or args.rate <= 0:
        parser.error('Steps, snapshot interval and learning rate must be positive')
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    train(args, stop)
