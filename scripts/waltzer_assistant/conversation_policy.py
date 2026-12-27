"""Learn from LFM3 at the states a live Waltzer assistant actually visits.

uv run --locked --group distillation python scripts/waltzer_assistant/conversation_policy.py \
    "$parent" "$course" "$lab/conversation-policy" --steps 48 --instruction "$effort"
Increase --steps to resume. Ctrl+C saves after the current turn.
"""

import argparse
import json
import signal
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import islice
from math import isfinite
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
import posttrain
import torch
from cf_plan import prefix
from conversation_feedback import Feedback, Tutor
from conversation_student import _hidden
from distill_alignment import divergence
from distill_data import TEACHER
from distill_lfm import LFM3
from model_tokenizer import Tokenizer
from shared import decoding
from shared._checkpoint_io import lock_run
from shared.precision import amp_dtype, autocast
from tool_calling import inference
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase


class Update:
    """Keep the sampled path and frozen teacher probabilities fixed across overflow retries."""

    def __init__(self, path: Feedback, tutor: Tutor, metrics: dict):
        self.path = path
        self.ordinary = len(tutor.vocab)
        self.stops = tutor.close, tutor.eod
        self.metrics = metrics

    def backward(self, model, scaler, inputs, targets):
        """Match conditional distributions, never maximize the likelihood of our own samples."""
        path = self.path
        with autocast():
            vectors = _hidden(model, inputs)
        states = vectors.detach().requires_grad_()
        labels = targets[0, path.start:]
        device = inputs.device
        ids = torch.as_tensor(path.ids, device=device, dtype=torch.long)
        mass = torch.as_tensor(path.mass, device=device)
        ends = torch.as_tensor(path.ends, device=device)
        totals = torch.zeros(3, device=device)
        event = offset = 0
        for phase, limit in enumerate((path.thinking_events, len(ends))):
            if event == limit:
                continue
            # Keep full-turn KL, plus an inverse-position bonus near each span's
            # start so a long tail of repetitions cannot drown out the first error.
            weights = torch.arange(1, limit - event + 1, device=device, dtype=torch.float32).reciprocal_()
            weights /= weights.sum() * (1 + (0 < path.thinking_events < len(ends)))
            begin = event
            while event < limit:
                # A score tile may end only at a shared byte boundary.
                end = min(limit, max(event + 1, int(path.ends.searchsorted(offset + 192, side='right'))))
                stop = int(path.ends[end - 1])
                positions = torch.arange(path.start + offset, path.start + stop, device=device)
                with autocast():
                    scores = model.scores(inputs, states, (torch.zeros_like(positions), positions))
                last = ends[event:end] - offset - 1
                first = torch.nn.functional.pad(last[:-1] + 1, (1, 0))
                kl = divergence(scores, labels[offset:stop], first, last, ids[event:end], mass[event:end],
                                self.ordinary, self.stops[phase], forward_kl=True)
                extra = kl.dot(weights[event - begin:end - begin])
                total = kl.sum()
                scaler.scale(total / len(ends) + 0.25 * extra).backward()
                totals[phase] += total.detach()
                totals[2] += extra.detach()
                event, offset = end, stop
        # All score tiles contributed to the same scaled gradient, including pointer keys.
        vectors.backward(states.grad)
        thought, answer, start = totals.tolist()
        mean = (thought + answer) / len(ends)
        self.metrics.update(forward_kl=mean, start_kl=start)
        if path.thinking_events:
            self.metrics['thinking_kl'] = thought / path.thinking_events
        if len(ends) > path.thinking_events:
            self.metrics['answer_kl'] = answer / (len(ends) - path.thinking_events)
        return mean + 0.25 * start


def _draws(position, model, *, requests, tutor, tokenizer, start, seed):
    """Advance one user turn per update. Keep the actual earlier replies in the saved cursor."""
    assistant = Assistant(model, tokenizer)
    teacher = tutor.teacher.model
    first, history = position or (start, [])
    with requests.open('rb') as stream:
        for row, raw in enumerate(islice(stream, first, None), first):
            case = json.loads(raw)
            for i in range(len(history), len(case['messages']), 2):
                messages = [*history, case['messages'][i]]
                request = {'tools': [], 'messages': messages}
                prompt = prefix(tokenizer, request)
                if len(prompt) >= model.embeddings.context_length:
                    # Even a leading THINK needs room for a teacher-scored prediction.
                    print('NO ROOM for follow-up', row, i // 2, 'prompt', len(prompt), flush=True)
                    break
                key = f"{seed}:{i // 2}:{case['id']}"
                draw = int.from_bytes(sha256(key.encode()).digest()[:8], 'big')
                before = monotonic()
                model.eval()
                turn = assistant.sample_turn(prompt, [], ReplySettings(seed=draw))
                model.train()
                sampled = monotonic()
                teacher.to('cuda')
                path = tutor.score(request, prompt, turn.tokens)
                # The teacher never runs backward. Give long student trajectories the full card.
                teacher.to('cpu')
                scored = monotonic()
                assert turn.response is not None
                complete = 'content' in turn.response
                more = complete and i + 2 < len(case['messages'])
                history = [*messages, turn.response] if more else []
                cursor = (row if more else row + 1, history)
                thinking = turn.planning or bool(turn.visible_start)
                pieces = turn.tokens[1:turn.visible_start - 1 if turn.visible_start else None] if thinking else []
                metrics = {**path.metrics, 'followup': int(bool(i)), 'complete': int(complete),
                           'thought': int(thinking), 'closed': int(bool(turn.visible_start)),
                           'sampled_tokens': len(turn.tokens), 'thinking_tokens': len(pieces),
                           'teacher_tokens': path.teacher_tokens, 'events': len(path.ends),
                           'thinking_events': path.thinking_events, 'explicit_mass': float(path.mass.sum(1).mean()),
                           'sample_s': sampled - before, 'teacher_s': scored - sampled}
                if len(pieces) >= 16:
                    grams = {tuple(pieces[j:j + 16]) for j in range(len(pieces) - 15)}
                    metrics['repeat16'] = 1 - len(grams) / (len(pieces) - 15)
                print('DRAW', row, i // 2, json.dumps(metrics), flush=True)
                mask = np.arange(len(path.tokens)) > path.start
                yield cursor, 'on_policy', [{'tokens': path.tokens, 'loss_mask': mask}], Update(path, tutor, metrics)
                if not more:
                    break
            history = []
    raise ValueError('No more training conversations')


def train(parent, course, run, steps, rate, start, seed, instruction, save_every, stop):
    """Bind the live policy, training-only conversation split and teacher to the child."""
    base = ToolBase.load(parent.parents[1] / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    requests = course / 'train.jsonl'
    split = json.loads((course / 'train.json').read_bytes())
    data = split['splits']['train']
    if (data['sha256'] != _sha256(requests) or split['tokenizer'] != base.tokenizer_sha256
            or '<THINK>' not in tokenizer.control_token_ids):
        raise ValueError('Expected the frozen conversation training split and matching THINK tokenizer')
    if not 0 <= start < data['rows']:
        raise ValueError('Start outside the training split')
    if not (run / 'latest.pt').exists() and any(
            f.name != 'progress.jsonl' and not f.name.startswith('.latest.pt.') for f in run.iterdir()):
        raise ValueError('Refusing to overwrite an existing run without latest.pt')
    identity = {'course': data['sha256'], 'start': start, 'seed': seed, 'teacher': TEACHER,
                'instruction': sha256(instruction.encode()).hexdigest(), 'sampling': asdict(ReplySettings()),
                'precision': str(amp_dtype()), 'torch': str(torch.__version__), 'transformers': version('transformers'),
                'config': _sha256(base.directory / 'config.json'), 'assistant': _sha256(Path(inference.__file__)),
                'decoder': _sha256(Path(decoding.__file__)),
                'objective': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                              ('conversation_policy', 'conversation_feedback', 'conversation_teacher',
                               'conversation_student', 'distill_alignment', 'distill_lfm')}}
    teacher = LFM3()
    if stop.is_set():
        return
    teacher.load()
    tutor = Tutor(teacher, tokenizer, instruction)

    def batches(position, model):
        """Reuse the optimizer's live parameters, not a second frozen inference copy."""
        yield from _draws(position, model, requests=requests, tutor=tutor, tokenizer=tokenizer,
                          start=start, seed=seed)

    posttrain.train_batches(base, steps, parent, run, rate, save_every, identity, batches, stop=stop, batch_size=1)


def main():
    """Run a bounded study, checkpointing the current history and optimizer together."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('course', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--steps', type=int, required=True, help='Cumulative successful student updates')
    parser.add_argument('--start', type=int, default=0, help='Zero-based first training conversation')
    parser.add_argument('--seed', type=int, default=91027)
    parser.add_argument('--rate', type=float, default=1e-5)
    parser.add_argument('--save-every', type=int, default=32)
    parser.add_argument('--instruction', default='', help='One teacher-only system message')
    args = parser.parse_args()
    if not args.parent.match('step-*.pt') or args.run.resolve() in (args.parent.resolve().parent, args.course.resolve()):
        parser.error('Choose a frozen step-N.pt parent and a separate child directory')
    if min(args.steps, args.save_every) < 1 or not isfinite(args.rate) or args.rate <= 0:
        parser.error('Choose a positive update count, interval and finite learning rate')
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    args.run.mkdir(parents=True, exist_ok=True)
    with lock_run(args.run):
        train(**vars(args), stop=stop)
    if stop.is_set():
        raise SystemExit(130)


if __name__ == '__main__':
    main()
