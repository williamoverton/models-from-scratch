"""Cache native LFM3 reasoning for verified Waltzer tool turns, and train from a fixed prefix."""

import argparse
import json
import signal
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
import torch
from cf_plan import completion, lesson, prefix
from conversation_student import _committed, _hidden, _record, _stop_cost
from conversation_teacher import Lessons, draw_group, publish, render
from distill_alignment import CommonSupport, Predictions, divergence
from distill_data import TEACHER
from distill_lfm import LFM3, TeacherTurn
from model_tokenizer import Tokenizer
from shared._checkpoint_io import lock_run
from shared.precision import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase

INSTRUCTION = (
    'Act as the assistant in the supplied conversation. Reason through the next decision from the user request, '
    'available tool definitions and results already in the transcript. The verified next response is private '
    'guidance: derive it from the evidence without mentioning this guidance. Check the choice of tool and each '
    'argument, or explain why the information available suffices to reply or requires clarification. Do not '
    'invent tool results or take further steps. After thinking, state the next decision in plain language.'
)


def teacher_spec():
    """Identify both the pinned LFM3 release and the teacher-only task."""
    return {**TEACHER, 'system': INSTRUCTION}


def mentor_prompt(teacher, case):
    """Render a teacher-only rationale request. No subsequent observation is available."""
    body = {'available_tools': case['tools'], 'transcript': case['messages'], 'verified_next_response': case['target']}
    request = {'messages': [{'role': 'user', 'content': json.dumps(body, ensure_ascii=False, separators=(',', ':'))}]}
    return render(teacher, request, INSTRUCTION)


def _manifest(course, tokenizer, context):
    """Bind native prompts and student event IDs to this lesson cache."""
    source = json.loads((course / 'manifest.json').read_bytes())
    mentor = source['splits']['mentor']
    if (source['format'] != 'waltzer-tool-rl-1' or _sha256(course / 'mentor.jsonl') != mentor['sha256']
            or mentor['teacher'] != teacher_spec() or source['context_length'] != context):
        raise ValueError('Unexpected tool course or mentor file')
    # The loader receives an in-memory tokenizer. Byte fallbacks and ordered merges determine its vocabulary.
    rules = [tokenizer.pretokenization, tokenizer.merges, dict(tokenizer.control_token_ids)]
    return {'format': 'waltzer-tool-mentor-1', 'teacher': TEACHER, 'source': mentor['sha256'],
            'rows': mentor['rows'], 'tokenizer': source['tokenizer'], 'context': context,
            'rules': sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest(),
            'system': INSTRUCTION, 'seed': 275519, 'top_k': 128}


def _align(teacher, tokenizer, support, manifest, case, index, native, generated, sampled):
    """Retain a complete reasoning span and its transition into the verified action."""
    record = {'id': case['id'], 'teacher_prompt': len(native), 'generated': len(generated)}
    if not generated or generated[-1] != teacher.stop:
        return dict(record, status='teacher_context'), None
    if teacher.close not in generated:
        return dict(record, status='missing_think_end'), None
    close = generated.index(teacher.close)
    thought = generated[:close]
    if not thought or any(i not in teacher.vocab for i in thought):
        return dict(record, status='invalid_thought'), None
    raw = b''.join(teacher.vocab[i] for i in thought)
    try:
        pieces = tokenizer.encode(raw.decode())
    except UnicodeDecodeError:
        return dict(record, status='invalid_utf8'), None
    prompt = prefix(tokenizer, case)
    answer = completion(tokenizer, case['target'])
    reply_tokens = len(pieces) + 2 + len(answer)
    record.update(reasoning_tokens=close, thinking=len(pieces), prompt_tokens=len(prompt),
                  answer_tokens=len(answer), reply_tokens=reply_tokens)
    if len(prompt) + reply_tokens - 1 > manifest['context']:
        return dict(record, status='student_context'), None

    # The teacher's public answer is not Waltzer's action language. Only score through </think>;
    # score() adds one more prediction for EOS that is not part of this aligned span.
    turn = TeacherTurn(native, generated[:close + 1])
    scores, = teacher.score([turn], top_k=manifest['top_k'], full_turn=True)
    span = slice(None, close + 1)
    predictions = Predictions(scores.ids[span], scores.logp[span], scores.observed[span], scores.stop[span])
    if sampled:
        logs = np.asarray(sampled[span])
        difference = np.abs(predictions.observed[:len(logs)] - logs)
        record['decode_mae'] = float(difference.mean())
        if not np.isfinite(difference).all() or record['decode_mae'] > 0.1:
            raise FloatingPointError(f'Native scoring disagrees with incremental teacher: {record}')
    events = support.project(raw, pieces, thought, predictions)
    record.update(status='complete', events=len(events.student), explicit_mass=float(events.mass.sum(1).mean()))
    # Rebuild the real prompt and action from the pinned source at consumption time.
    arrays = {'source_row': index, 'thought': np.asarray(pieces, dtype=np.int32), 'student': events.student,
              'ids': events.ids, 'mass': events.mass}
    return record, arrays


def prepare(lab, course, directory, until, lanes, batch_size):
    """Finish a cumulative number of lessons or pause at a recoverable native prefix."""
    pause = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: pause.set())
    base = ToolBase.load(lab / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    manifest = _manifest(course, tokenizer, base.config.context_length)
    if manifest['tokenizer'] != base.tokenizer_sha256:
        raise ValueError('Course requires a different tokenizer')
    cache = Lessons(directory, manifest)
    if cache.count >= until:
        print('READY', cache.count, 'lessons')
        return
    if until - cache.count > manifest['rows'] - cache.position:
        raise ValueError('Not enough remaining mentor turns for the requested lesson count')
    teacher = LFM3()
    support = CommonSupport(tokenizer.vocabulary, teacher.vocab, tokenizer.control_token_ids['<END_THINK>'], teacher.close)
    drawing = directory / 'drawing'
    drawing.mkdir(exist_ok=True)
    teacher.load()
    with (course / 'mentor.jsonl').open('rb') as stream:
        for _ in range(cache.position):
            next(stream)
        while cache.count < until and not pause.is_set():
            width = min(batch_size if lanes else 1, until - cache.count, manifest['rows'] - cache.position)
            if not width:
                raise ValueError(f'Mentor turns exhausted after {cache.count} complete lessons')
            cases = [json.loads(next(stream)) for _ in range(width)]
            prompts = [case['lfm_prompt'] for case in cases]
            started = monotonic()
            staging = [drawing / f'{cache.position + i:08d}.json' for i in range(width)]
            seed = manifest['seed'] + cache.position
            generated, sampled, elapsed = draw_group(teacher, prompts, lanes, 8192, pause, seed, staging)
            for i, case in enumerate(cases):
                if pause.is_set():
                    break  # draw_group staged both complete and unfinished paths.
                scoring = monotonic()
                row, arrays = _align(teacher, tokenizer, support, manifest, case, cache.position,
                                     prompts[i], generated[i], sampled[i])
                if row['status'] == 'student_context':
                    archive = directory / 'over-context'
                    archive.mkdir(exist_ok=True)
                    payload = np.asarray(generated[i], dtype='<i4').tobytes()
                    publish(archive / f'{cache.position:08d}.i32', payload)
                    row['native_sha256'] = sha256(payload).hexdigest()
                row.update(generation_s=elapsed[i], scoring_s=monotonic() - scoring, seed=seed, lanes=lanes, batch=width)
                cache.commit(row, arrays)
                if arrays is None:
                    print('SKIPPED', json.dumps(row), flush=True)
                staging[i].unlink(missing_ok=True)
            print('SAVED', cache.count, 'of', until, 'requests', cache.position, 'skipped', cache.position - cache.count,
                  'supervised tokens', cache.tokens, 'group seconds', round(monotonic() - started, 2),
                  'peak MiB', torch.cuda.max_memory_allocated() // 2**20, flush=True)
    if pause.is_set():
        print('PAUSED', cache.count, flush=True)
        raise SystemExit(130)
    print('READY', cache.count, 'lessons', flush=True)


class ToolLessons:
    """Authenticate a fixed journal prefix. Later appends do not change a run's receipt."""

    def __init__(self, directory: Path, course: Path, tokenizer, count: int):
        if count < 1:
            raise ValueError('Expected a positive lesson count')
        raw = (directory / 'manifest.json').read_bytes()
        manifest = json.loads(raw)
        self.context = manifest['context']
        if manifest != _manifest(course, tokenizer, self.context):
            raise ValueError('Unexpected teacher, tokenizer, mentor source or cache format')
        self.directory = directory
        self.tokenizer = tokenizer
        self.chains = _committed(directory, count)
        self.identity = {'count': count, 'manifest': sha256(raw).hexdigest(), 'prefix': self.chains[-1].hex()}
        self.source = course / 'mentor.jsonl'
        self.offsets = []
        digest = bytes(32)
        with self.source.open('rb') as stream, (directory / 'journal.jsonl').open('rb') as journal:
            for index, line in enumerate(journal):
                record = json.loads(line)
                offset = stream.tell()
                case = json.loads(stream.readline())
                if record['source_row'] != index or case['id'] != record['id']:
                    raise ValueError('Mentor journal does not match the source sequence')
                if record['status'] != 'complete':
                    continue
                raw, digest = _record(directory, len(self.offsets), digest, self.chains)
                with np.load(BytesIO(raw), allow_pickle=False) as data:
                    if data['source_row'].item() != index:
                        raise ValueError('Teaching record belongs to a different mentor turn')
                self.offsets.append(offset)
                if len(self.offsets) == count:
                    break

    def update(self, index: int):
        """Reassemble the unprivileged student prompt and the corresponding target distributions."""
        if not 0 <= index < len(self.chains):
            raise IndexError(index)
        previous = self.chains[index - 1] if index else bytes(32)
        raw, _ = _record(self.directory, index, previous, self.chains)
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            thought, widths, ids, mass = data['thought'], data['student'], data['ids'], data['mass']
        with self.source.open('rb') as stream:
            stream.seek(self.offsets[index])
            case = json.loads(stream.readline())
        prompt = prefix(self.tokenizer, case)
        controls = self.tokenizer.control_token_ids
        ordinary = len(self.tokenizer.vocabulary)
        close = controls['<END_THINK>']
        reply = [controls['<THINK>'], *thought.tolist(), close, *completion(self.tokenizer, case['target'])]
        ends = 1 + widths.cumsum(dtype=np.int64)
        if (not len(thought) or np.any(thought < 0) or np.any(thought >= ordinary)
                or not len(ends) or widths[-1] != 1 or np.any(widths <= 0) or ends[-1] != len(thought) + 2
                or ids.shape != mass.shape or not np.array_equal(ids[:, 0], np.asarray(reply)[ends - 1])
                or len(prompt) + len(reply) - 1 > self.context):
            raise ValueError('Invalid aligned tool lesson')
        objective = _Objective(len(prompt) - 1, len(reply), ends, ids, mass, ordinary, close)
        return lesson(prompt, reply), objective


class _Objective:
    """Divide a demonstration between THINK boundaries, reasoning and the verified action."""

    def __init__(self, start, length, ends, ids, mass, ordinary, close):
        self.start, self.length = start, length
        self.ends, self.ids, self.mass = ends, ids, mass
        self.ordinary, self.close = ordinary, close
        self.metrics = {}

    def backward(self, model, scaler, inputs, targets):
        """Accumulate each bounded head tile before backpropagating through the shared states."""
        device = inputs.device
        inputs = inputs[:, :self.start + self.length]
        labels = targets[0, self.start:self.start + self.length]
        with autocast():
            vectors = _hidden(model, inputs)
        states = vectors.detach().requires_grad_()
        ids = torch.as_tensor(self.ids, device=device, dtype=torch.long)
        mass = torch.as_tensor(self.mass, device=device, dtype=torch.float32)
        ends = torch.as_tensor(self.ends, device=device)
        totals = torch.zeros(7, device=device)
        answer = int(self.ends[-1])

        def score(begin, stop):
            """Score one slice with the whole causal prefix available for copying."""
            positions = torch.arange(self.start + begin, self.start + stop, device=device)
            with autocast():
                return model.scores(inputs, states, (torch.zeros_like(positions), positions))

        # Keep each common byte path whole, including every factor of split events.
        event, offset = 0, 1
        while event < len(self.ends):
            end = max(event + 1, int(self.ends.searchsorted(offset + 192, side='right')))
            stop = int(self.ends[end - 1])
            begin = 0 if event == 0 else offset
            scores = score(begin, stop)
            last = ends[event:end] - offset - 1
            first = torch.nn.functional.pad(last[:-1] + 1, (1, 0))
            aligned = scores[offset - begin:]
            kl = divergence(aligned, labels[offset:stop], first, last, ids[event:end],
                            mass[event:end], self.ordinary, self.close, forward_kl=True).sum() / len(ends)
            nll = torch.nn.functional.cross_entropy(scores, labels[begin:stop], reduction='none')
            hard = nll[offset - begin:].sum() / (answer - 1)
            totals[1] += kl.detach()
            totals[3] += hard.detach()

            # Sum stop/continue decisions over shared prefixes. Averaging over the
            # block would dilute its single ending as the reasoning gets longer.
            decisions = _stop_cost(aligned, last, ids[event:end], mass[event:end], self.ordinary, self.close)
            totals[5] += decisions.detach()
            boundaries = 0.7 * decisions
            if event == 0:
                totals[0] = nll[0].detach()
                boundaries = boundaries + nll[0]
            if end == len(self.ends):
                # The last aligned label is END_THINK, before the first action token.
                totals[4] = nll[-1].detach()
                boundaries = boundaries + 0.3 * nll[-1]

            # Split the structural third equally between opening and stopping.
            loss = (0.5 * boundaries + 0.7 * kl + 0.3 * hard) / 3
            totals[6] += loss.detach()
            scaler.scale(loss).backward()
            event, offset = end, stop
        for begin in range(answer, self.length, 192):
            stop = min(begin + 192, self.length)
            ce = torch.nn.functional.cross_entropy(score(begin, stop), labels[begin:stop], reduction='sum')
            ce = ce / (self.length - answer)
            totals[2] += ce.detach()
            loss = ce / 3
            totals[6] += loss.detach()
            scaler.scale(loss).backward()
        # The detached leaf accumulated already-scaled query AND prefix-key gradients from every tile.
        vectors.backward(states.grad)
        opening, kl, action, hard, closing, decisions, total = totals.tolist()
        self.metrics = {'open_nll': opening, 'close_nll': closing, 'stop_continue_ce': decisions,
                        'thinking_kl': kl, 'thinking_ce': hard, 'action_ce': action, 'thinking_events': len(ends),
                        'thinking_tokens': answer - 2, 'action_tokens': self.length - answer,
                        'supervised_tokens': self.length}
        return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('course', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--until', type=int, required=True, help='Cumulative complete lessons')
    parser.add_argument('--lanes', type=int, default=8, help='Parallel native decode slots; 0 uses Transformers')
    parser.add_argument('--batch-size', type=int, default=32, help='Mentor requests per decode group')
    args = parser.parse_args()
    if args.until < 1 or args.batch_size < 1 or args.lanes < 0:
        parser.error('Expected positive lesson count and batch size, nonnegative lanes')
    args.directory.mkdir(parents=True, exist_ok=True)
    with lock_run(args.directory):
        prepare(**vars(args))
