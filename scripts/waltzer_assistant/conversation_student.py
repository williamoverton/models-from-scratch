"""Continue a THINK checkpoint on complete, aligned teacher replies.

.venv/bin/python scripts/waltzer_assistant/conversation_student.py \
    "$parent" "$root/lessons" "$root/student" --steps 32
Send SIGINT or SIGTERM to save after the current update. Increase --steps to resume.
"""

import argparse
import json
import signal
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Event

import numpy as np
import posttrain
import torch
from distill_alignment import divergence
from menu_reference import MenuReference
from model_tokenizer import Tokenizer
from shared._checkpoint_io import lock_run
from shared.model import LoopBlock, _read_blocks
from shared.precision import autocast
from tool_calling.settings import MICROBATCH_TOKENS
from tool_calling.tool_base import ToolBase
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Lesson:
    """A complete THINK and answer, with both aligned stop events."""

    tokens: np.ndarray
    start: int
    ends: np.ndarray
    thinking_events: int
    ids: np.ndarray
    mass: np.ndarray

    @classmethod
    def load(cls, raw, tokenizer):
        """Keep the complete prompt as unsupervised input, including prior assistant turns."""
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            prompt, reply = data['prompt'], data['reply']
            widths, ids, mass = data['student'], data['ids'], data['mass']
            thinking_events = int(data['thinking_events'].item())
        controls = tokenizer.control_token_ids
        if not len(prompt) or prompt[-1] != controls['<ASSISTANT>']:
            raise ValueError('Lesson must end its prompt at the assistant boundary')
        tokens = np.concatenate((prompt, reply, [controls['<END_OF_DOCUMENT>']]), dtype=np.int64)
        # Ends are exclusive target offsets. The first target, THINK, has no teacher event.
        ends = 1 + widths.cumsum(dtype=np.int64)
        if (not 0 < thinking_events < len(ends) or widths[thinking_events - 1] != 1 or widths[-1] != 1
                or np.any(widths <= 0) or ends[-1] != len(reply) + 1 or ids.shape != mass.shape
                or not np.array_equal(ids[:, 0], tokens[len(prompt) + ends - 1])):
            raise ValueError('Aligned events do not describe the complete thought, answer and stops')
        boundary = ends[thinking_events - 1] - 1
        if (reply[0] != controls['<THINK>'] or reply[boundary] != controls['<END_THINK>']
                or np.any(reply < 0) or np.count_nonzero(reply >= len(tokenizer.vocabulary)) != 2):
            raise ValueError('Expected THINK, ordinary thought pieces, END_THINK and ordinary answer pieces')
        return cls(tokens, len(prompt) - 1, ends, thinking_events, ids, mass)

    def row(self):
        """Supply the standard shifted training packer with an assistant-only mask."""
        mask = np.zeros(len(self.tokens), dtype=bool)
        mask[self.start + 1:] = True
        return {'tokens': self.tokens, 'loss_mask': mask}


def _loop_step(block, vectors, index, memory):
    """Replay with the original keys, not a dictionary mutated by later blocks."""
    updated = memory.copy()
    return block(vectors, pass_index=index, memory=updated), updated


def _hidden(model, inputs):
    """Recompute long sequences block by block, preserving both cross-loop gradient paths."""
    if inputs.size(1) <= MICROBATCH_TOKENS:
        return model.hidden(inputs)
    vectors = model.embeddings(inputs)
    for layer in model.blocks:
        if not isinstance(layer, LoopBlock):
            vectors = checkpoint(layer, vectors, use_reentrant=False)
            continue
        original, memory = vectors, {}
        core = layer.core
        for index in range(layer.passes):
            if index:
                vectors = layer.reenter(original, vectors)
            start = vectors
            history = [start]
            for position, block in enumerate(core, 1):
                vectors, memory = checkpoint(_loop_step, block, vectors, index, memory, use_reentrant=False)
                if position in core.read_after:
                    history.append(vectors - start)
                    query = core.queries[core.read_after[position]]
                    vectors = checkpoint(_read_blocks, vectors, tuple(history), query, use_reentrant=False)
                    start = vectors
    return vectors


def _stop_cost(scores, last, ids, mass, ordinary, boundary):
    """Match stop vs continue at one-to-one events and at the real end of this span."""
    # For split paths the teacher's last position and the student's last position
    # need not see the same bytes. An omitted stop there is not a negative label.
    terminal = ids[:, 0] == boundary
    shared = terminal | (ids[:, 1] == boundary)
    probability = torch.where(terminal, mass[:, 0], mass[:, 1])
    odds = scores[:, boundary] - scores[:, :ordinary].logsumexp(1)
    cost = torch.nn.functional.binary_cross_entropy_with_logits(odds[last], probability, reduction='none')
    return (cost * shared).sum()


def _start_weights(lesson, device):
    """Split one unit between the two text spans, restarting inverse position after END_THINK."""
    weights = torch.zeros(len(lesson.ends), device=device)
    for begin, end in ((0, lesson.thinking_events), (lesson.thinking_events, len(weights))):
        # The last event is a stop, not the first text piece of an empty span.
        if end - begin > 1:
            span = torch.arange(1, end - begin, device=device, dtype=torch.float32).reciprocal_()
            weights[begin:end - 1] = 0.5 * span / span.sum()
    return weights


def _conversation(model, scaler, inputs, targets, lesson, ordinary, stops, batch_size,
                  boundary_weight, distill_stops, start_weight):
    """Backpropagate each score tile immediately, then traverse the causal backbone once."""
    with autocast():
        vectors = _hidden(model, inputs)
    states = vectors.detach().requires_grad_()
    device = inputs.device
    ids = torch.as_tensor(lesson.ids, device=device, dtype=torch.long)
    mass = torch.as_tensor(lesson.mass, device=device, dtype=torch.float32)
    ends = torch.as_tensor(lesson.ends, device=device)
    totals = torch.zeros(9, device=device)
    weights = _start_weights(lesson, device) if start_weight else None
    event, offset = 0, 1
    while event < len(ends):
        # Never cut through an aligned path. The selected-query API gathers a copy
        # of the prefix keys per query, so bound the query count as well as logits.
        phase = int(event >= lesson.thinking_events)
        limit = len(ends) if phase else lesson.thinking_events
        end = min(limit, max(event + 1, int(lesson.ends.searchsorted(offset + 192, side='right'))))
        stop = int(lesson.ends[end - 1])
        # Include the opening THINK in the first CE tile, but not the aligned paths.
        start = 0 if event == 0 else offset
        positions = torch.arange(lesson.start + start, lesson.start + stop, device=device)
        with autocast():
            scores = model.scores(inputs, states, (torch.zeros_like(positions), positions))
        last = ends[event:end] - offset - 1
        first = torch.nn.functional.pad(last[:-1] + 1, (1, 0))
        nll = torch.nn.functional.cross_entropy(scores, targets[start:stop], reduction='none')
        hard = nll.sum() / len(targets)
        divergences = divergence(scores[offset - start:], targets[offset:stop], first, last, ids[event:end],
                                 mass[event:end], ordinary, stops[phase], forward_kl=True)
        kl = divergences.sum()
        soft = kl / len(ends)
        loss = 0.7 * soft + 0.3 * hard
        if weights is not None:
            # Add emphasis without removing any of the full-turn targets.
            start_kl = divergences.dot(weights[event:end])
            totals[8] += start_kl.detach()
            loss = loss + start_weight * start_kl
        # Each structural decision occurs once, whether the text has 20 tokens or 2,000.
        if event == 0:
            totals[4] += nll[0].detach()
            if boundary_weight:
                loss = loss + boundary_weight / 3 * nll[0]
        if end == limit:
            totals[5 + phase] += nll[-1].detach()
        if distill_stops:
            cost = _stop_cost(scores[offset - start:], last, ids[event:end], mass[event:end], ordinary, stops[phase])
            totals[7] += cost.detach()
            loss = loss + boundary_weight / 3 * cost
        elif boundary_weight and end == limit:
            loss = loss + boundary_weight / 3 * nll[-1]
        scaler.scale(loss / batch_size).backward()
        totals[:2] += torch.stack((hard.detach(), soft.detach()))
        totals[2 + phase] += kl.detach()
        event, offset = end, stop
    # The leaf gradient is already scaled, including both query and prefix-key contributions.
    vectors.backward(states.grad)
    return totals


class Update:
    """Keep the same teacher records for all retries of one optimizer step."""

    def __init__(self, lessons, tokenizer, boundary_weight, distill_stops, start_weight, menu, step):
        self.lessons = lessons
        self.boundary_weight = boundary_weight
        self.distill_stops = distill_stops
        self.start_weight = start_weight
        self.menu = menu
        self.step = step
        self.ordinary = len(tokenizer.vocabulary)
        controls = tokenizer.control_token_ids
        self.stops = (controls['<END_THINK>'], controls['<END_OF_DOCUMENT>'])
        self.metrics = {}

    def backward(self, model, scaler, inputs, targets):
        """Remove only batch padding. Give every conversation equal weight."""
        totals = torch.zeros(9, device=inputs.device)
        count = len(self.lessons)
        for i, lesson in enumerate(self.lessons):
            length = len(lesson.tokens) - 1
            totals += _conversation(model, scaler, inputs[i:i + 1, :length], targets[i, lesson.start:length],
                                    lesson, self.ordinary, self.stops, count, self.boundary_weight,
                                    self.distill_stops, self.start_weight)
        hard_sum, soft_sum, thinking_kl, answer_kl, opening, closing, eod, decisions, start_kl = totals.tolist()
        hard, soft = hard_sum / count, soft_sum / count
        events = sum(len(x.ends) for x in self.lessons)
        thinking_events = sum(x.thinking_events for x in self.lessons)
        tokens = sum(int(x.ends[-1]) for x in self.lessons)
        thinking_tokens = sum(int(x.ends[x.thinking_events - 1]) for x in self.lessons)
        self.metrics = {'hard_ce': hard, 'forward_kl': soft, 'events': events, 'supervised_tokens': tokens,
                        'thinking_tokens': thinking_tokens, 'answer_tokens': tokens - thinking_tokens,
                        'thinking_events': thinking_events, 'answer_events': events - thinking_events,
                        'thinking_kl': thinking_kl / thinking_events, 'answer_kl': answer_kl / (events - thinking_events),
                        'open_nll': opening / count, 'close_nll': closing / count, 'stop_nll': eod / count,
                        'explicit_mass': sum(float(x.mass.sum(dtype=np.float64)) for x in self.lessons) / events}
        if self.distill_stops:
            self.metrics['stop_continue_ce'] = decisions / count
        if self.start_weight:
            self.metrics['start_kl'] = start_kl / count
        stops = decisions if self.distill_stops else closing + eod
        markers = self.boundary_weight * (opening + stops) / (3 * count)
        loss = 0.7 * soft + 0.3 * hard + markers + self.start_weight * start_kl / count
        if self.menu is not None:
            # Score the small original prompts after freeing the long lesson activations.
            drift = self.menu.loss(model, self.step)
            scaler.scale(self.menu.weight * drift).backward()
            self.metrics['menu_kl'] = drift.item()
            loss += self.menu.weight * self.metrics['menu_kl']
        return loss


def _committed(directory, count):
    """Only a complete journal line commits a lesson, not the earlier NPZ and receipt writes."""
    chains = []
    with (directory / 'journal.jsonl').open('rb') as journal:
        for line in journal:
            if not line.endswith(b'\n'):
                break
            row = json.loads(line)
            if row['status'] != 'complete':
                continue
            if row['lesson'] != len(chains):
                raise ValueError('Nonsequential teaching records')
            chains.append(bytes.fromhex(row['chain']))
            if len(chains) == count:
                return chains
    raise ValueError(f'Need {count} committed lessons; only {len(chains)} available')


def _record(directory, index, previous, chains):
    """Verify the exact bytes against the frozen journal prefix and the preceding receipt."""
    path = directory / f'{index:08d}.npz'
    raw = path.read_bytes()
    digest = sha256(previous + sha256(raw).digest()).digest()
    if digest != chains[index] or path.with_suffix('.sha256').read_text().strip() != digest.hex():
        raise ValueError(f'Lesson receipt mismatch: {path}')
    return raw, digest


def train(parent, directory, run, steps, rate, batch_size, save_every,
          boundary_weight, distill_stops, start_weight, menu_weight, stop):
    """Bind the immutable manifest and the consumed prefix, never the growing suffix."""
    base = ToolBase.load(parent.parents[1] / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    raw = (directory / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    if manifest['format'] != 'waltzer-conversation-2' or manifest['tokenizer'] != base.tokenizer_sha256:
        raise ValueError('Unexpected lesson format or tokenizer')
    latest = run / 'latest.pt'
    chains = _committed(directory, steps * batch_size)
    digest = bytes(32)
    if latest.exists():
        state = posttrain._state(latest)
        if state['position'] != state['step'] * batch_size:
            raise ValueError('Checkpoint cursor does not match the requested batch size')
        if state['position'] > len(chains):
            raise ValueError('Checkpoint is already beyond the requested target')
        for i in range(state['position']):
            _, digest = _record(directory, i, digest, chains)
        del state
    elif any(p.name != 'progress.jsonl' and not p.name.startswith('.latest.pt.') for p in run.iterdir()):
        raise ValueError('Refusing to overwrite an existing run without latest.pt')

    # train_batches compares this nested receipt on restore and saves it atomically
    # with position after successful updates. Overflow retries never advance the stream.
    receipt = {'manifest': sha256(raw).hexdigest(), 'prefix': digest.hex()}
    source = {'conversation': receipt}
    if boundary_weight:
        source['boundary_weight'] = boundary_weight
    if distill_stops:
        source['distill_stops'] = True
    if start_weight:
        source['start_weight'] = start_weight
    menu = MenuReference(parent, menu_weight) if menu_weight else None
    if menu is not None:
        source['menu_reference'] = menu.identity

    def batches(position, _model):
        """Verify each new record before handing it to the optimizer."""
        previous = digest
        while position < steps * batch_size:
            lessons = []
            for _ in range(batch_size):
                data, previous = _record(directory, position, previous, chains)
                lessons.append(Lesson.load(data, tokenizer))
                position += 1
            receipt['prefix'] = previous.hex()
            update = Update(lessons, tokenizer, boundary_weight, distill_stops, start_weight,
                            menu, position // batch_size - 1)
            yield position, 'conversation', [x.row() for x in lessons], update

    posttrain.train_batches(base, steps, parent, run, rate, save_every, source, batches,
                            stop=stop, batch_size=batch_size)


def main():
    """Run a separate child and publish a resumable checkpoint on interruption."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--steps', type=int, required=True, help='Absolute successful updates in this child')
    parser.add_argument('--rate', type=float, default=5e-6)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--save-every', type=int, default=32)
    parser.add_argument('--boundary-weight', type=float, default=0.,
                        help='Add this weight times mean CE at THINK, END_THINK and EOD')
    parser.add_argument('--distill-stops', action='store_true',
                        help='For the two extra stop losses match LFM3 stop/continue probabilities throughout each span')
    parser.add_argument('--start-weight', type=float, default=0.,
                        help='Extra inverse-position teacher KL, shared between thinking and answer text')
    parser.add_argument('--menu-weight', type=float, default=0.,
                        help="Match the frozen parent's opening distribution on its original training menus")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_every) <= 0 or not isfinite(args.rate) or args.rate <= 0:
        parser.error('Require positive steps, batch size, save interval and finite learning rate')
    if not isfinite(args.boundary_weight) or args.boundary_weight < 0:
        parser.error('Boundary weight must be finite and nonnegative')
    if args.distill_stops and not args.boundary_weight:
        parser.error('Choose a positive --boundary-weight for stop/continue training')
    if not isfinite(args.start_weight) or args.start_weight < 0:
        parser.error('Start weight must be finite and nonnegative')
    if not isfinite(args.menu_weight) or args.menu_weight < 0:
        parser.error('Menu weight must be finite and nonnegative')
    if not args.parent.match('step-*.pt') or args.run.resolve() in (args.parent.resolve().parent, args.directory.resolve()):
        parser.error('Use a frozen step-N.pt parent and a separate child directory')
    stop = Event()

    def pause(signum, frame):
        """Leave checkpoint publication to the update boundary."""
        stop.set()

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    args.run.mkdir(parents=True, exist_ok=True)
    with lock_run(args.run):
        train(**vars(args), stop=stop)
    if stop.is_set():
        raise SystemExit(130)


if __name__ == '__main__':
    main()
