"""Continue a frozen Waltzer assistant with LFM3, outcome RL and protected rehearsal."""

import argparse
import json
import signal
import subprocess
import sys
from math import isfinite
from pathlib import Path
from random import Random
from threading import Event

import posttrain
import torch
from cf_plan import completion, lesson, prefix
from conversation_student import _hidden
from model_tokenizer import Tokenizer
from shared import decoding
from shared._checkpoint_io import lock_run
from shared.precision import amp_dtype, autocast
from tool_calling import inference
from tool_calling.inference import Assistant
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase
from tool_calling.training import _backward
from tool_rl_episode import decisions, evaluate, play, split_rows
from tool_rl_teacher import ToolLessons
from torch.nn import functional as F

DRAWS = 4
POLICY_WEIGHT = 0.1


def advantages(paths):
    """Leave-one-out returns to go. A failed next decision cannot earn the previous call's credit."""
    length = len(paths[0].remaining)
    for i in range(length):
        returns = [p.reward - 0.5 * min(i, p.correct) / length for p in paths]
        for path, value in zip(paths, returns, strict=True):
            if i < len(path.steps):
                # Include the zero self-difference so a tied group is exactly zero in floating point.
                advantage = sum(value - other for other in returns) / (len(paths) - 1)
                if advantage:
                    yield *path.steps[i], advantage


def _policy_gradient(model, scaler, assistant, rules, prompt, turn, weight):
    """Differentiate the sampled IDs, including optional thinking, the proposal and its stop."""
    device = assistant.device
    ordinary = len(assistant.tokenizer.vocabulary)
    # Use the chat sampler's own phase table. Training draws have no other logit transforms.
    phases = []
    phase = 0
    for token in turn.tokens:
        phases.append(phase)
        phase = rules[phase][max(0, token - ordinary + 1)]
        if phase < 0:
            raise ValueError('Sampled a transition forbidden by the policy')
    phases = torch.tensor(phases, device=device)
    sequence = torch.tensor([prompt + turn.tokens], device=device)
    inputs, labels = sequence[:, :-1], sequence[0, len(prompt):]
    with autocast():
        vectors = _hidden(model, inputs)
    # Score bounded tiles, carrying gradients through every copy key and both loops.
    states = vectors.detach().requires_grad_()
    total = torch.zeros((), device=device)
    for begin in range(0, len(turn.tokens), 192):
        end = min(begin + 192, len(turn.tokens))
        positions = torch.arange(begin, end, device=device) + len(prompt) - 1
        with autocast():
            scores = model.scores(inputs, states, (torch.zeros_like(positions), positions))
        illegal = assistant.rules[bool(turn.tools)][phases[begin:end], 1:] < 0
        scores[:, ordinary:].masked_fill_(illegal, -torch.inf)
        loss = F.cross_entropy(scores, labels[begin:end], reduction='sum') * weight
        scaler.scale(loss).backward()
        total += loss.detach()
    vectors.backward(states.grad)
    return total


class OutcomeUpdate:
    """Freeze one sampled group across scaler retries. Ties still teach the recorded action."""

    def __init__(self, assistant, rules, paths, kind):
        self.assistant, self.rules = assistant, rules
        self.policy = list(advantages(paths))
        summaries = [p.summary() for p in paths]
        self.metrics = {f'{kind}_{key}': sum(r[key] for r in summaries) / len(paths) for key in summaries[0]}
        self.metrics[f'{kind}_mixed'] = int(bool(self.policy))
        self.metrics[f'{kind}_invalid'] = sum(p.failure == 'invalid' for p in paths) / len(paths)

    def backward(self, model, scaler, inputs, targets):
        """Bound the sampled gradient separately, then add the supervised next decision."""
        policy = torch.zeros((), device=inputs.device)
        for prompt, turn, advantage in self.policy:
            policy += _policy_gradient(model, scaler, self.assistant, self.rules, prompt, turn,
                                       POLICY_WEIGHT * advantage / DRAWS)
        if self.policy:
            # GradScaler unscales later, in posttrain._update. Never clip away the anchor.
            torch.nn.utils.clip_grad_norm_(model.parameters(), scaler.get_scale())
        _, anchor = _backward(model, scaler, inputs, targets)
        self.metrics.update(anchor_ce=anchor, policy_loss=policy.item())
        return anchor + self.metrics['policy_loss']


def _needed(steps):
    """Each four-update cycle starts with one new LFM3 lesson."""
    return (steps + 3) // 4


def _receipt(lessons, count):
    """Bind only consumed lessons, so another wave can extend the teacher journal."""
    return {'manifest': lessons.identity['manifest'], 'count': count,
            'prefix': lessons.chains[count - 1].hex() if count else bytes(32).hex()}


def train(args, base, manifest, stop):
    """Start a separate child or resume at its next draw, retaining the parent's AdamW state."""
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    lessons = ToolLessons(args.course / 'teacher', args.course, tokenizer, _needed(args.steps))
    training = split_rows(args.course, 'train', base.tokenizer_sha256)
    replay = split_rows(args.course, 'replay', base.tokenizer_sha256)
    panels = {name: split_rows(args.course, name, base.tokenizer_sha256)[:8] for name in ('validation', 'chains')}
    latest = args.run / 'latest.pt'
    done = 0
    if latest.exists():
        state = posttrain._state(latest)
        done = state['step']
        if done != state['position'] or done > args.steps:
            raise ValueError('Invalid cursor or checkpoint already past target')
        del state
    receipt = _receipt(lessons, _needed(done))
    source = {'course': _sha256(args.course / 'manifest.json'), 'mentor': receipt,
              'config': _sha256(base.directory / 'config.json'), 'rl': not args.no_rl,
              'decoder': _sha256(Path(decoding.__file__)), 'assistant': _sha256(Path(inference.__file__)),
              'precision': str(amp_dtype()), 'torch': str(torch.__version__),
              'objective': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                            ('tool_rl', 'tool_rl_episode', 'tool_rl_teacher', 'distill_alignment',
                             'conversation_student', 'posttrain')}}

    def batches(position, model):
        """Alternate whole tasks and later states without leaking a reference into a rollout."""
        assistant = Assistant(model, tokenizer)
        rules = assistant.rules[True].tolist()  # All v3 training tasks offer at least one tool.
        while position < args.steps:
            cycle, phase = divmod(position, 4)
            if phase == 0:
                row, objective = lessons.update(cycle)
                family = 'lfm3'
                receipt.update(_receipt(lessons, cycle + 1))
            elif phase == 2:
                row = replay[cycle]
                family, objective = 'replay_' + row['family'], None
            else:
                case = training[2 * cycle + int(phase == 3)]
                indices = decisions(case)
                rng = Random(f"{manifest['seed']}:{position}")
                start = 0 if phase == 1 else rng.randrange(1, len(indices))
                family = 'full' if not start else 'suffix'
                offset = indices[start]
                prompt = prefix(tokenizer, {'tools': case['tools'], 'messages': case['messages'][:offset]})
                row = lesson(prompt, completion(tokenizer, case['messages'][offset]))
                objective = None
                if not args.no_rl:
                    paths = [play(assistant, case, start, rng.getrandbits(63), training=True) for _ in range(DRAWS)]
                    objective = OutcomeUpdate(assistant, rules, paths, family)
            position += 1
            yield position, family, [row], objective

    def assess(model):
        """Small, fixed, no-hints panels before the first update and at publications."""
        assistant = Assistant(model, tokenizer)
        return {f'{name}_{key}': value for name, cases in panels.items()
                for key, value in evaluate(assistant, cases, stop=stop).items()}

    posttrain.train_batches(base, args.steps, args.parent, args.run, args.rate, args.save_every,
                            source, batches, assess, stop=stop, batch_size=1)


def main():
    """Generate missing teacher records in a separate process, freeing the 2080 before RL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('course', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--steps', type=int, required=True, help='Cumulative successful student updates')
    parser.add_argument('--rate', type=float, default=2e-6)
    parser.add_argument('--save-every', type=int, default=128)
    parser.add_argument('--lanes', type=int, default=8, help='Concurrent native LFM3 decoding slots')
    parser.add_argument('--no-rl', action='store_true', help='Matched control: identical lessons, no policy gradients')
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1 or args.lanes < 0 or not isfinite(args.rate) or args.rate <= 0:
        parser.error('Choose positive update count, interval and learning rate, and nonnegative teacher lanes')
    lab = args.parent.parents[1]
    if (not args.parent.match('step-*.pt') or args.run.resolve().parent != lab.resolve()
            or args.run.resolve() in (args.parent.resolve().parent, args.course.resolve()) or args.run.is_symlink()):
        parser.error('Choose a frozen step-N.pt parent and a separate child directory in its lab')
    base = ToolBase.load(lab / 'base')
    base.read_tokenizer()
    manifest = json.loads((args.course / 'manifest.json').read_bytes())
    if (manifest['format'] != 'waltzer-tool-rl-1' or manifest['parent']['sha256'] != _sha256(args.parent)
            or manifest['tokenizer'] != base.tokenizer_sha256 or manifest['context_length'] != base.config.context_length):
        parser.error('Wrong parent, tokenizer or tool course')
    splits = manifest['splits']
    if (args.steps // 2 > splits['train']['rows'] or (args.steps + 1) // 4 > splits['replay']['rows']
            or _needed(args.steps) > splits['mentor']['rows']):
        parser.error('Target exceeds the prepared course')
    stop = Event()
    teacher = None

    def pause(*_):
        """Propagate a supervisor stop even when only the parent received the signal."""
        stop.set()
        if teacher is not None:
            teacher.terminate()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, pause)
    args.run.mkdir(exist_ok=True)
    with lock_run(args.run):
        if not (args.run / 'latest.pt').exists() and any(
                f.name != 'progress.jsonl' and not f.name.startswith('.latest.pt.') for f in args.run.iterdir()):
            raise ValueError('Refusing to overwrite an existing run without latest.pt')
        command = [sys.executable, str(Path(__file__).with_name('tool_rl_teacher.py')), str(lab), str(args.course),
                   str(args.course / 'teacher'), '--until', str(_needed(args.steps)), '--lanes', str(args.lanes)]
        teacher = subprocess.Popen(command)
        if stop.is_set():
            teacher.terminate()
        status = teacher.wait()
        teacher = None
        if status or stop.is_set():
            raise SystemExit(130 if stop.is_set() else status)
        train(args, base, manifest, stop)
    if stop.is_set():
        raise SystemExit(130)


if __name__ == '__main__':
    main()
