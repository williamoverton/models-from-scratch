"""Align complete native LFM3 turns, from thinking through the final answer and stop.

Each atomic journal entry commits one source request. Only usable, naturally stopped
answers advance the contiguous lesson index consumed by conversation_student.py.
"""

import argparse
import json
import signal
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
import torch
from cf_plan import prefix
from conversation_decode import Decoder
from distill_alignment import CommonSupport, Predictions
from distill_data import TEACHER
from distill_lfm import LFM3, TeacherTurn
from model_tokenizer import Tokenizer
from shared._checkpoint_io import lock_run
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase


def publish(path, data):
    """Publish complete bytes before advancing the source cursor."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


class Lessons:
    """Keep the teacher source cursor separate from the count of trainable replies."""

    def __init__(self, directory, identity):
        self.directory = directory
        info = directory / 'manifest.json'
        if not info.exists():
            publish(info, json.dumps(identity, indent=2).encode())
        elif json.loads(info.read_bytes()) != identity:
            raise ValueError('Different tokenizer, teacher or source data: use a new directory')
        self.position = self.count = self.tokens = 0
        self.digest = bytes(32)
        self.journal = directory / 'journal.jsonl'
        if self.journal.exists():
            with self.journal.open('rb+') as stream:
                for line in stream:
                    if not line.endswith(b'\n'):
                        stream.truncate(stream.tell() - len(line))
                        break
                    row = json.loads(line)
                    if row['source_row'] != self.position:
                        raise ValueError('Nonsequential teacher journal')
                    if row['status'] == 'complete':
                        path = self.directory / f'{self.count:08d}.npz'
                        self.digest = sha256(self.digest + bytes.fromhex(_sha256(path))).digest()
                        if self.digest.hex() != row['chain'] or path.with_suffix('.sha256').read_text().strip() != row['chain']:
                            raise ValueError(f'Corrupt teaching record: {path}')
                        self.count += 1
                        self.tokens += row['reply_tokens']
                    self.position += 1

    def commit(self, record, arrays=None):
        """Write a linked receipt before publishing a successful request in the journal."""
        if arrays is not None:
            path = self.directory / f'{self.count:08d}.npz'
            temporary = path.with_suffix('.partial')
            with temporary.open('wb') as out:
                np.savez(out, **arrays)
            temporary.replace(path)
            self.digest = sha256(self.digest + bytes.fromhex(_sha256(path))).digest()
            publish(path.with_suffix('.sha256'), (self.digest.hex() + '\n').encode())
            record.update(lesson=self.count, chain=self.digest.hex())
            self.count += 1
            self.tokens += record['reply_tokens']
        record['source_row'] = self.position
        with self.journal.open('ab') as stream:
            stream.write(json.dumps(record).encode() + b'\n')
        self.position += 1


def render(teacher, case, instruction):
    """Steer the teacher through its own template, never by stopping its generation."""
    messages = case['messages']
    if instruction:
        messages = [{'role': 'system', 'content': instruction}, *messages]
    text = teacher.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=True)
    if not text.endswith('<think>'):
        raise ValueError('Expected the native LFM3 start of reasoning')
    return teacher.tokenizer.encode(text, add_special_tokens=False)


@torch.inference_mode()
def generate(teacher, prompt, pause, seed):
    """Use one unpadded prefix so the native positional limit applies to this request alone."""
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    class Pause(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return pause.is_set()

    config = GenerationConfig.from_pretrained(teacher.root, local_files_only=True)
    config.max_length = teacher.model.config.max_position_embeddings
    if len(prompt) > 1024:
        # Continuing a long path must not materialize its entire feed-forward workspace at once.
        config.prefill_chunk_size = 512
    inputs = torch.tensor([prompt], dtype=torch.long, device='cuda')
    torch.cuda.manual_seed(seed)
    outputs = teacher.model.generate(input_ids=inputs, generation_config=config,
                                     stopping_criteria=StoppingCriteriaList([Pause()]))
    return outputs[0, len(prompt):].tolist()


@torch.inference_mode()
def draw_group(teacher, prompts, lanes, lane_tokens, pause, seed, staging):
    """Save completed turns and unfinished prefixes before allocating any larger KV cache."""
    paths, sampled, elapsed = [], [], []
    for path in staging:
        tokens, logp, seconds = json.loads(path.read_bytes()) if path.exists() else ([], [], 0.)
        paths.append(tokens)
        sampled.append(logp)
        elapsed.append(seconds)
    pending = [i for i, path in enumerate(paths) if not path or path[-1] != teacher.stop]

    def save(indices, start):
        """Staged draws are not lessons. Only the journal can make them trainable."""
        seconds = (monotonic() - start) / len(indices)
        for i in indices:
            elapsed[i] += seconds
            publish(staging[i], json.dumps([paths[i], sampled[i], elapsed[i]], allow_nan=False).encode())

    # A single lane needs no graph-sized second copy of the native prefill cache.
    while lanes > 1 and pending and not pause.is_set():
        size = min(lane_tokens, teacher.model.config.max_position_embeddings)
        # A resumed native suffix has no incremental scores. Keep graph scores a contiguous prefix.
        active = [i for i in pending if len(paths[i]) == len(sampled[i]) and len(prompts[i]) + len(paths[i]) < size]
        if active:
            start = monotonic()
            decoder = Decoder(teacher, min(lanes, len(active)), size)
            decoder.draw(prompts, paths, sampled, active, pause, seed)
            del decoder
            save(active, start)
            pending = [i for i in pending if not paths[i] or paths[i][-1] != teacher.stop]
            print('DECODED', len(paths) - len(pending), 'of', len(paths), 'cache', size,
                  'pieces', sum(map(len, paths)), flush=True)
        if size == teacher.model.config.max_position_embeddings:
            break
        lane_tokens *= 2
        lanes //= 2
        # The next source group uses the next sequential seed, not this continuation stream.
        seed += 1 << 32
    # Native generation is also the reference path when no graph slots were requested.
    for i in pending:
        if pause.is_set():
            break
        if len(prompts[i]) + len(paths[i]) < teacher.model.config.max_position_embeddings:
            start = monotonic()
            paths[i].extend(generate(teacher, prompts[i] + paths[i], pause, seed + i))
            save([i], start)
    return paths, sampled, elapsed


def align(teacher, tokenizer, support, limit, case, native, generated, sampled):
    """Train both text spans and map the native transitions to Waltzer's own control vocabulary."""
    record = {'id': case['id'], 'source': case['source'], 'turn': (len(case['messages']) + 1) // 2,
              'teacher_prompt': len(native), 'generated': len(generated)}
    if not generated or generated[-1] != teacher.stop:
        return dict(record, status='teacher_context'), None
    if teacher.close not in generated:
        return dict(record, status='missing_think_end'), None
    close = generated.index(teacher.close)
    spans = (generated[:close], generated[close + 1:-1])
    record.update(reasoning_tokens=close, public_tokens=len(spans[1]))
    if not spans[1] or any(i not in teacher.vocab for span in spans for i in span):
        return dict(record, status='non_text'), None
    raw = [b''.join(teacher.vocab[i] for i in span) for span in spans]
    try:
        strings = [data.decode() for data in raw]
    except UnicodeDecodeError:
        return dict(record, status='invalid_utf8'), None
    prompt = prefix(tokenizer, {'messages': case['messages'], 'tools': []})
    encoded = [tokenizer.encode(text) for text in strings]
    controls = tokenizer.control_token_ids
    reply = [controls['<THINK>'], *encoded[0], controls['<END_THINK>'], *encoded[1]]
    record.update(prompt_tokens=len(prompt), reply_tokens=len(reply), words=len(strings[1].split()),
                  thinking=len(encoded[0]), answer=len(encoded[1]))
    # The shifted final prediction is EOD. No portion of either text span gets shortened.
    if len(prompt) + len(reply) > limit:
        return dict(record, status='student_context'), None
    predictions, = teacher.score([TeacherTurn(native, generated[:-1])], top_k=128, full_turn=True)
    if sampled:
        # The two paths use different kernel shapes. Gross changes in logp indicate corrupt cache state.
        difference = np.abs(predictions.observed[:len(sampled)] - np.asarray(sampled))
        record.update(decode_mae=float(difference.mean()), decode_max=float(difference.max()))
        if not np.isfinite(difference).all() or difference.mean() > 0.1:
            raise FloatingPointError(f'Native prefill disagrees with incremental teacher: {record}')
    sections = []
    for i, index in enumerate((slice(None, close + 1), slice(close + 1, None))):
        part = Predictions(predictions.ids[index], predictions.logp[index],
                           predictions.observed[index], predictions.stop[index])
        sections.append(support[i].project(raw[i], encoded[i], spans[i], part))
    mass = np.concatenate([s.mass for s in sections])
    count = len(sections[0].student)
    record.update(status='complete', events=len(mass), thinking_events=count,
                  explicit_mass=float(mass.sum(1).mean()))
    for name, section in zip(('thinking', 'answer'), sections, strict=True):
        record[name + '_mass'] = float(section.mass.sum(1).mean())
        record[name + '_split'] = int(np.count_nonzero((section.student > 1) | (section.teacher > 1)))
        record[name + '_many'] = int(np.count_nonzero((section.student > 1) & (section.teacher > 1)))
    arrays = {'prompt': np.asarray(prompt, dtype=np.int32), 'reply': np.asarray(reply, dtype=np.int32),
              'student': np.concatenate([s.student for s in sections]), 'thinking_events': count,
              'ids': np.concatenate([s.ids for s in sections]), 'mass': mass}
    return record, arrays


def prepare(lab, requests, directory, until, source_rows, batch_size, lanes, lane_tokens, instruction):
    """Resume at the next original request, leaving each completed lesson available for repeated study."""
    base = ToolBase.load(lab / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    teacher = LFM3()
    support = (CommonSupport(tokenizer.vocabulary, teacher.vocab, tokenizer.control_token_ids['<END_THINK>'], teacher.close),
               CommonSupport(tokenizer.vocabulary, teacher.vocab, base.eod_token_id, teacher.stop))
    manifest = {'format': 'waltzer-conversation-2', 'tokenizer': base.tokenizer_sha256, 'teacher': TEACHER,
                'source': _sha256(requests), 'context': base.config.context_length, 'top_k': 128,
                'sampling': 'native-thinking', 'seed': 275519, 'generation': _sha256(teacher.root / 'generation_config.json')}
    if instruction:
        manifest['system'] = instruction
    if json.loads(requests.with_suffix('.json').read_bytes())['sha256'] != manifest['source']:
        raise ValueError('Unexpected training prompt file')
    cache = Lessons(directory, manifest)
    pause = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: pause.set())
    def remaining():
        """Count whole input groups for throughput or exact usable lessons for a fixed comparison."""
        return until - cache.count if until is not None else source_rows - cache.position

    if remaining() <= 0:
        return
    teacher.load()
    drawing = directory / 'drawing'
    drawing.mkdir(exist_ok=True)
    version = _sha256(Path(__file__))
    engine = _sha256(Path(__file__).with_name('conversation_decode.py'))
    print('TEACHER', version, 'from', cache.count, 'requests', cache.position, flush=True)
    with requests.open('rb') as stream:
        for _ in range(cache.position):
            next(stream)
        while remaining() > 0 and not pause.is_set():
            start = monotonic()
            cases, prompts = [], []
            width = batch_size if lanes else 1
            for _ in range(min(width, remaining())):
                line = stream.readline()
                if not line:
                    break
                case = json.loads(line)
                cases.append(case)
                prompts.append(render(teacher, case, instruction))
            if not cases:
                raise ValueError('No more training conversations')
            seed = manifest['seed'] + cache.position
            staging = [drawing / f'{cache.position + i:08d}.json' for i in range(len(cases))]
            generated, sampled, elapsed = draw_group(teacher, prompts, lanes, lane_tokens, pause, seed, staging)
            draw_seconds = monotonic() - start
            before = cache.count
            for i, (case, native, path, logs) in enumerate(zip(cases, prompts, generated, sampled, strict=True)):
                if pause.is_set() and (not path or path[-1] != teacher.stop):
                    break
                row, lesson = align(teacher, tokenizer, support, base.config.context_length, case, native, path, logs)
                if row['status'] == 'student_context':
                    # Preserve the intact native turn for later study without claiming Waltzer saw it.
                    archive = directory / 'over-context'
                    archive.mkdir(exist_ok=True)
                    payload = np.asarray(path, dtype='<i4').tobytes()
                    publish(archive / f'{cache.position:08d}.i32', payload)
                    row['native_sha256'] = sha256(payload).hexdigest()
                row.update(version=version, engine=engine, seed=seed, batch=len(prompts), lanes=lanes,
                           lane_tokens=lane_tokens, generation_s=elapsed[i])
                cache.commit(row, lesson)
                staging[i].unlink(missing_ok=True)
            print('SAVED', cache.count, 'requests', cache.position, 'accepted', cache.count - before,
                  'thinking+answer', cache.tokens, 'generated', sum(map(len, generated)), 'draw_s', round(draw_seconds, 2),
                  'total_s', round(monotonic() - start, 2), 'peak_mib', torch.cuda.max_memory_allocated() // 2**20,
                  flush=True)
    print('PAUSED' if pause.is_set() else 'READY', cache.count, 'replies', cache.tokens, 'tokens', flush=True)
    if pause.is_set():
        raise SystemExit(130)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('requests', type=Path)
    parser.add_argument('directory', type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--until', type=int, help='Cumulative number of complete lessons')
    target.add_argument('--source-rows', type=int, help='Cumulative number of requests including over-context turns')
    parser.add_argument('--instruction', help='Teacher-only system message. Thinking stays enabled without a token cap.')
    parser.add_argument('--batch-size', type=int, default=32, help='Requests per scoring group')
    parser.add_argument('--lanes', type=int, default=8, help='Concurrent native decode slots; 0 uses Transformers generate')
    parser.add_argument('--lane-tokens', type=int, default=8192,
                        help='Initial KV positions per lane. Longer turns continue in larger caches.')
    args = parser.parse_args()
    count = args.until if args.until is not None else args.source_rows
    if args.batch_size < 1 or args.lanes < 0 or count < 1 or args.lane_tokens < 256:
        parser.error('Require a positive group and target, nonnegative lanes and room for the sliding window')
    args.directory.mkdir(parents=True, exist_ok=True)
    with lock_run(args.directory):
        prepare(**vars(args))
