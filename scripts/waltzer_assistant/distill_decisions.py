"""Distil aligned alternatives in a frozen supervised lesson plan, not LFM3's tool protocol.

uv run --locked --group distillation python scripts/waltzer_assistant/distill_decisions.py \
    "$parent" "$work/field-views.jsonl" policy-fields --steps 576 --rate 4e-6 --kd-weight 1.5
Repeat after SIGINT to resume. Use another name and --kd-weight 0 for the same labels alone.
"""

import argparse
import json
import signal
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Event

import policy_pack
import posttrain
import torch
from cf_plan import _key
from distill_data import MAX_LENGTH, TEACHER, exclusion_hash
from distill_lfm import LFM3
from lesson_plan import BATCH
from model_tokenizer import Tokenizer
from shared._checkpoint_io import lock_run
from shared.precision import amp_dtype, autocast
from tool_calling.batching import IGNORE_TARGET
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase
from torch.nn.utils.rnn import pad_sequence


def _conditional(logits, candidates):
    """Normalize over the listed alternatives only. Each row has two to four distinct IDs."""
    # Match the column meaning (e.g. addition), not the raw ID or spelling across tokenizers.
    ids = torch.tensor([row + [-1] * (4 - len(row)) for row in candidates], device=logits.device)
    selected = logits.gather(1, ids.clamp_min(0)).float()
    return selected.masked_fill(ids < 0, -1e9).log_softmax(1)


@torch.no_grad()
def _preferences(teacher, tasks):
    """Project only native states just before the decisions, two teacher prefixes at a time."""
    model = teacher.model
    if model is None:
        raise ValueError('Load the teacher before scoring decisions')
    parts = []
    for i in range(0, len(tasks), 2):
        pair = tasks[i:i + 2]
        # Right padding is in the causal future of every requested hidden state.
        ids = pad_sequence([torch.tensor(t['native']) for t in pair], batch_first=True,
                           padding_value=teacher.tokenizer.pad_token_id).to('cuda')
        hidden = model.model(ids, use_cache=False).last_hidden_state
        rows = [j for j, t in enumerate(pair) for _ in t['choices']]
        events = [e for t in pair for e in t['choices']]
        logits = model.lm_head(hidden[rows, [e[3] for e in events]])
        parts.append(_conditional(logits, [e[4] for e in events]).exp())
    return torch.cat(parts)


def _validate(batch, rows, tokenizer, held, teacher):
    """Require a masked history and one contiguous answer. Offsets count supervised pieces only."""
    assistant = tokenizer.control_token_ids['<ASSISTANT>']
    for row in rows:
        tokens, mask = row['tokens'], row['loss_mask']
        start = mask.index(True)
        if (len(tokens) != len(mask) or not start or tokens[start - 1] != assistant or not all(mask[start:])
                or len(tokens) > MAX_LENGTH or _key(tokens[:start]) in held):
            raise ValueError('Invalid lesson or reserved evaluation history')
    for task in batch['tasks']:
        row = task['row']
        start = row['loss_mask'].index(True)
        for kind, at, student, before, native, correct in task['choices']:
            if (kind not in ('arg', 'symbol', 'answer') or not 2 <= len(student) <= 4 or len(native) != len(student)
                    or len(set(native)) != len(native) or len(set(student)) != len(student)
                    or min(native) < 0 or not 0 <= correct < len(student)
                    or (teacher and any(i not in teacher.vocab and not (
                        kind == 'answer' and i == teacher.stop) for i in native))
                    or any(i not in tokenizer.vocabulary and not (
                        kind == 'answer' and i == tokenizer.control_token_ids['<END_OF_DOCUMENT>']) for i in student)
                    or not 0 <= before < len(task['native']) or not 0 <= at < len(row['tokens']) - start
                    or row['tokens'][start + at] != student[correct]):
                raise ValueError('Expected disjoint aligned alternatives at a labeled decision')


class DecisionLoss:
    """Full supervised CE plus conditional soft choices, divided by the original batch target count."""

    def __init__(self, tasks, rows, teacher, weight):
        self.rows = rows
        self.tasks = tasks
        self.weight = weight
        self.count = sum(sum(row['loss_mask']) for row in rows)
        active = [t for t in tasks if t['choices']]
        self.targets = _preferences(teacher, active) if teacher and active else None
        self.metrics = {'decisions': sum(len(t['choices']) for t in active),
                        'teacher_inputs': sum(len(t['native']) for t in active) if teacher else 0}

    def _slice(self, model, scaler, x, y, start, offset):
        """Find each decision within the row-major active targets of this unpadded slice."""
        active = (y != IGNORE_TARGET).nonzero(as_tuple=True)
        with autocast():
            logits = model.scores(x, model.hidden(x), active)
        hard = torch.nn.functional.cross_entropy(logits.float(), y[active], reduction='sum')
        soft = hard.new_zeros(())
        indices, candidates = [], []
        if self.targets is not None:
            base = 0
            for task in self.tasks[start:start + len(x)]:
                for _, at, ids, *_ in task['choices']:
                    indices.append(base + at)
                    candidates.append(ids)
                base += sum(task['row']['loss_mask'])
            if indices:
                logp = _conditional(logits[indices], candidates)
                soft = -(self.targets[offset:offset + len(indices)] * logp).sum()
        loss = (hard + self.weight * soft) / self.count
        scaler.scale(loss).backward()
        return len(indices), torch.stack((loss.detach(), hard.detach() / self.count, soft.detach()))

    def backward(self, model, scaler, inputs, targets):
        """Bound activations with both models resident. Retry overflows using the same teacher scores."""
        totals = torch.zeros(3, device=inputs.device)
        start = seen = 0
        while start < len(self.rows):
            end = start + 1
            width = len(self.rows[start]['tokens']) - 1
            while end < len(self.rows):
                longer = max(width, len(self.rows[end]['tokens']) - 1)
                if (end + 1 - start) * longer > MAX_LENGTH:
                    break
                width = longer
                end += 1
            used, values = self._slice(model, scaler, inputs[start:end, :width].contiguous(),
                                       targets[start:end, :width], start, seen)
            seen += used
            totals += values
            start = end
        if self.targets is not None and seen != len(self.targets):
            raise ValueError('Unconsumed teacher decisions')
        loss, hard, soft = totals.tolist()
        self.metrics.update(hard_loss=hard, choice_loss=soft / max(seen, 1))
        return loss


def train(args, directory, stop):
    """Resume only at a complete update from the exact same plan, teacher and loss."""
    lab = args.parent.parents[1]
    base = ToolBase.load(lab / 'base')
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    held = policy_pack.reserved(lab, tokenizer)
    data = args.plan.read_bytes()
    spec = args.plan.with_suffix('.json').read_bytes()
    meta = json.loads(spec)
    if (meta['sha256'] != sha256(data).hexdigest() or meta['teacher'] != TEACHER
            or meta['tokenizer'] != base.tokenizer_sha256 or meta['held'] != exclusion_hash(held)
            or meta['steps'] != data.count(b'\n') or not 0 < args.steps <= meta['steps']
            or ('parent' in meta and meta['parent'] != _sha256(args.parent))):
        raise ValueError('Changed decisions, teacher, tokenizer, parent, split or invalid step count')
    identity = {'spec': sha256(spec).hexdigest(), 'code': _sha256(Path(__file__)), 'weight': args.kd_weight,
                'teacher': TEACHER, 'teacher_code': _sha256(Path(__file__).with_name('distill_lfm.py')),
                'precision': str(amp_dtype()), 'torch': str(torch.__version__), 'transformers': version('transformers')}
    teacher = LFM3() if args.kd_weight else None
    if teacher and not stop.is_set():
        teacher.load()
    if stop.is_set():
        return

    def batches(offset, model):
        """Keep every supervised reply in the control, omitting only the conditional term."""
        stream = BytesIO(data)
        stream.seek(offset)
        while line := stream.readline():
            batch = json.loads(line)
            tasks = batch['tasks']
            rows = [task['row'] for task in tasks] + batch['review']
            _validate(batch, rows, tokenizer, held, teacher)
            yield stream.tell(), 'decisions', rows, DecisionLoss(tasks, rows, teacher, args.kd_weight)

    posttrain.train_batches(base, args.steps, args.parent, directory, args.rate, args.save_every,
                            identity, batches, stop=stop, batch_size=BATCH)


def main():
    """Keep this bounded study separate from normal pretraining and the chat default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('run')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--rate', type=float, required=True)
    parser.add_argument('--kd-weight', type=float, required=True)
    parser.add_argument('--save-every', type=int, default=512)
    args = parser.parse_args()
    if not args.parent.match('*/step-*.pt') or not args.parent.stem[5:].isdigit():
        parser.error('Choose an immutable step-N.pt snapshot in a run directory')
    directory = args.parent.parents[1] / args.run
    if (not args.run.startswith('policy-') or args.run != directory.name
            or directory.is_symlink() or directory == args.parent.parent):
        parser.error('Choose a separate policy- run name without directories or symlinks')
    if (not isfinite(args.rate) or args.rate <= 0 or not isfinite(args.kd_weight)
            or args.kd_weight < 0 or args.save_every <= 0):
        parser.error('Use a positive rate and save interval, and a nonnegative teacher weight')
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    directory.mkdir(exist_ok=True)
    with lock_run(directory):
        if not (directory / 'latest.pt').exists() and any(
            p.name != 'progress.jsonl' and not p.name.startswith('.latest.pt.') for p in directory.iterdir()
        ):
            parser.error('Refusing to overwrite an unrelated run without a checkpoint')
        train(args, directory, stop)
    if stop.is_set():
        raise SystemExit(130)


if __name__ == '__main__':
    main()
