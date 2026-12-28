"""Train plain, multi-turn Smol-SmolTalk from a Waltzer base on one GPU.

uv run --locked python scripts/waltzer_assistant/smol_chat.py \
    trained-models/waltzer/assistant-rd-20261225 smol-chat-20261228 --minutes 60

Use the same run name for another timed session. SIGINT and SIGTERM save at an
update boundary. Chat with the original 32K tokenizer using chat.py --spaced.
"""

import argparse
import signal
import sys
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from random import Random
from threading import Event

import posttrain
import pyarrow.parquet as pq
import torch
from model_tokenizer import Tokenizer
from open_trace_train import trace_losses
from shared._checkpoint_io import lock_run
from shared.precision import autocast
from tool_calling.batching import Record, pack_batch
from tool_calling.framing import format_record, spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.settings import MICROBATCH_TOKENS, ToolSettings
from tool_calling.tool_base import ToolBase

BATCH = 3
BLOCK = 96
SEED = 281228


def conversation(tokenizer, messages):
    """Keep every answered exchange; Waltzer has no separate system control."""
    if messages[0]['role'] == 'system':
        instruction = messages.pop(0)['content']
        messages[0]['content'] = instruction + '\n\n' + messages[0]['content']
    if messages[-1]['role'] == 'user':
        messages.pop()
    if not messages or any(m['role'] != ('user', 'assistant')[i % 2] for i, m in enumerate(messages)):
        raise ValueError('Expected alternating Smol-SmolTalk messages')
    return format_record(tokenizer, spaced_case({'tools': [], 'messages': messages}))


def blocks(table, tokenizer, context, position):
    """Shuffle conversations, then group similar lengths within each small random block."""
    order = list(range(len(table)))
    Random(SEED).shuffle(order)
    start, offset = position or (0, 0)
    while True:
        cursor = start
        rows = []
        while len(rows) < BLOCK:
            row = conversation(tokenizer, table[order[cursor % len(order)]].as_py())
            cursor += 1
            if len(row['tokens']) <= context + 1:
                rows.append(row)
        rows.sort(key=lambda r: len(r['tokens']))
        groups = [rows[i:i + BATCH] for i in range(0, BLOCK, BATCH)]
        Random(SEED + start).shuffle(groups)
        for i in range(offset, len(groups)):
            # Resume by rebuilding only the current block, not all previous draws.
            next_position = (start, i + 1) if i + 1 < len(groups) else (cursor, 0)
            yield next_position, groups[i], cursor - start - BLOCK if i == 0 else 0
        start, offset = cursor, 0


class ChatLoss:
    """Train all replies in one causal pass, without adding stops to chat history."""

    def __init__(self, rows, tokenizer, skipped=0):
        self.user = tokenizer.control_token_ids['<USER>']
        self.end = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
        self.lengths = [len(row['tokens']) - 1 for row in rows]
        turns = sum(row['tokens'].count(self.user) for row in rows)
        self.count = sum(sum(row['loss_mask']) for row in rows) + turns - len(rows)
        self.metrics = {'input_tokens': sum(self.lengths), 'supervised_tokens': self.count,
                        'assistant_turns': turns, 'oversize_chats': skipped}

    def add_stops(self, inputs, targets):
        """At the final answer token predict EOD, but feed the real next USER as input."""
        targets[:, :-1].masked_fill_(inputs[:, 1:] == self.user, self.end)

    def backward(self, model, scaler, inputs, targets):
        """Use ordinary token-mean SFT, recomputing activations for long records only."""
        self.add_stops(inputs, targets)
        if inputs.size(1) <= MICROBATCH_TOKENS:
            return posttrain._backward(model, scaler, inputs, targets)[1]
        total = torch.zeros((), device=inputs.device)
        for i, length in enumerate(self.lengths):
            with autocast():
                losses = trace_losses(model, inputs[i:i + 1, :length], targets[i:i + 1, :length], 0)
                loss = losses.sum() / self.count
            scaler.scale(loss).backward()
            total += loss.detach()
        return total.item()


@torch.inference_mode()
def validate(model, examples, tokenizer):
    """Score supplied answers on a fixed development slice, never on a training batch."""
    total = torch.zeros((), device='cuda')
    count = 0
    for row in examples:
        objective = ChatLoss([row], tokenizer)
        record = Record(torch.tensor(row['tokens']), torch.tensor(row['loss_mask']), 'chat')
        inputs, targets = pack_batch([record], total.device)
        objective.add_stops(inputs, targets)
        with autocast():
            total += trace_losses(model, inputs, targets, 0).sum()
        count += objective.count
    return {'dev_nll': (total / count).item(), 'dev_tokens': count}


def train(lab, run, minutes, stop):
    """Start from FP32 base weights, or restore only this run's own latest state."""
    base = ToolBase.load(lab / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    data = lab / 'sources/smol-smoltalk/data'
    paths = sorted(data.glob('train-*.parquet'))
    test, = data.glob('test-*.parquet')
    identity = {'smol_chat': {p.name: _sha256(p) for p in [*paths, test]}, 'seed': SEED,
                'block': BLOCK, 'script': _sha256(Path(__file__))}
    table = pq.read_table([str(p) for p in paths], columns=['messages'], use_threads=False)['messages']
    heldout = pq.ParquetFile(test).read_row_group(0, columns=['messages'])['messages']
    examples = (conversation(tokenizer, x.as_py()) for x in heldout)
    dev = list(islice((r for r in examples if len(r['tokens']) <= base.config.context_length + 1), 32))

    def batches(position, _model):
        """Start the session clock after loading, warm-up validation and checkpoint restore."""
        print('SESSION', datetime.now(UTC).isoformat(), 'minutes', minutes,
              'train conversations', len(table), 'cursor', position, flush=True)
        signal.setitimer(signal.ITIMER_REAL, minutes * 60)
        for cursor, rows, skipped in blocks(table, tokenizer, base.config.context_length, position):
            yield cursor, 'chat', rows, ChatLoss(rows, tokenizer, skipped)

    posttrain.train_batches(base, sys.maxsize, None, run, ToolSettings.learning_rate, 2000,
                            identity, batches, lambda model: validate(model, dev, tokenizer),
                            stop=stop, batch_size=BATCH)
    latest = run / 'latest.pt'
    if latest.exists():
        step = posttrain._state(latest)['step']
        snapshot = run / f'step-{step}.pt'
        if not snapshot.exists():
            snapshot.hardlink_to(latest)
        print('SNAPSHOT', snapshot, datetime.now(UTC).isoformat(), flush=True)


def main():
    """Keep timed sessions interruptible and isolated from other lab checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('name')
    parser.add_argument('--minutes', type=int, required=True)
    args = parser.parse_args()
    run = args.lab / args.name
    if args.minutes <= 0 or run.is_symlink() or run.resolve().parent != args.lab.resolve():
        parser.error('Choose positive minutes and a separate child of the lab')
    run.mkdir(exist_ok=True)
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, lambda *_: stop.set())
    with lock_run(run):
        if not (run / 'latest.pt').exists() and any(p.name != 'progress.jsonl' for p in run.iterdir()):
            parser.error('Refusing to overwrite an existing directory without a checkpoint')
        train(args.lab, run, args.minutes, stop)


if __name__ == '__main__':
    main()
