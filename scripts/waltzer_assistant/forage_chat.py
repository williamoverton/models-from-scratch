"""Fill Forage's user-only memory scenarios with complete direct LFM3 replies.

uv run --locked --group distillation python scripts/waltzer_assistant/forage_chat.py ROOT WORK
"""

import argparse
import json
import signal
from pathlib import Path
from threading import Event
from time import monotonic

from conversation_teacher import draw_group, publish
from distill_lfm import LFM3, REPO, REVISION
from overnight_pack import held_out, normalized
from shared._checkpoint_io import lock_run
from tool_calling.prepare_data import _sha256

TRAIN = 'd5f551376697b951fadfc89a1f0fd712aa6cc562b6f4c61d38227141b98ba100'
INSTRUCTION = ('Respond naturally and concisely as a helpful assistant. Use details the user has shared '
               'when relevant. Answer direct questions directly. Do not invent personal details.')
SEED = 291226
GROUP = 128


def _scenarios(path, reserved):
    """Use only the original user turns, never scripted replies, probes or reward criteria."""
    if _sha256(path) != TRAIN:
        raise ValueError('Expected the pinned Forage memory training split')
    with path.open('rb') as stream:
        for row in map(json.loads, stream):
            questions = [turn['user'] for turn in json.loads(row['scenario'])['turns']]
            if not any(normalized(text) in reserved for text in questions):
                yield row['id'], questions


def _prompt(teacher, history, question):
    """Render just the causal prefix in Liquid's native direct-answer template."""
    messages = [{'role': 'system', 'content': INSTRUCTION}, *history, {'role': 'user', 'content': question}]
    text = teacher.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
    if not text.endswith('<think></think>'):
        raise ValueError('Unexpected teacher answer boundary')
    return teacher.tokenizer.encode(text, add_special_tokens=False)


def _answer(teacher, path):
    """Keep the whole answer only if it ended naturally and contains plain text."""
    if not path or path[-1] != teacher.stop or any(i not in teacher.vocab for i in path[:-1]):
        return None
    try:
        answer = b''.join(teacher.vocab[i] for i in path[:-1]).decode()
    except UnicodeDecodeError:
        return None
    return answer if answer.strip() else None


def _teach(root, work, pause):
    """Commit each wave of replies before advancing those dialogues to the next user turn."""
    directory = root / 'overnight-20261228/forage'
    held, _ = held_out(root, work)
    questions = dict(_scenarios(directory / 'data/memory/train.jsonl', held))
    teacher = LFM3()
    manifest = {'source': TRAIN, 'teacher': REPO, 'revision': REVISION, 'instruction': INSTRUCTION,
                'seed': SEED, 'group': GROUP, 'scenarios': list(questions), 'script': _sha256(Path(__file__))}
    target = directory / 'teacher'
    target.mkdir(exist_ok=True)
    with lock_run(target):
        info = target / 'manifest.json'
        if info.exists() and json.loads(info.read_bytes()) != manifest:
            raise ValueError('Different source or teacher settings. Use a new teacher directory.')
        if not info.exists():
            publish(info, json.dumps(manifest, indent=2).encode())
        output = target / 'dialogues.jsonl'
        if output.exists():
            print('READY', output, _sha256(output))
            return
        histories = {key: [] for key in questions}
        tokens = skipped = replies = 0
        start = monotonic()
        index = 0
        while not pause.is_set():
            # Refilling the group after each wave lets short and long scenarios progress together.
            active = [k for k, h in histories.items() if h is not None and len(h) < 2 * len(questions[k])][:GROUP]
            if not active:
                rows = (json.dumps({'id': k, 'messages': h}) + '\n' for k, h in histories.items() if h is not None)
                publish(output, ''.join(rows).encode())
                print('READY', output, _sha256(output), 'complete', len(histories) - skipped,
                      'incomplete', skipped, 'replies', replies, 'generated tokens', tokens)
                return
            wave = target / f'wave-{index:04d}.json'
            users = [questions[k][len(histories[k]) // 2] for k in active]
            if not wave.exists():
                if teacher.model is None:
                    teacher.load()
                prompts = [_prompt(teacher, histories[k], user) for k, user in zip(active, users, strict=True)]
                staging = [target / f'draw-{index:04d}-{i:03d}.json' for i in range(len(active))]
                paths, _, _ = draw_group(teacher, prompts, 16, 4096, pause, SEED + index, staging)
                if pause.is_set():
                    break
                publish(wave, json.dumps(dict(zip(active, paths, strict=True))).encode())
                for path in staging:
                    path.unlink(missing_ok=True)
            paths = json.loads(wave.read_bytes())
            if list(paths) != active:
                raise ValueError(f'Unexpected dialogue order at {wave}')
            for k, question in zip(active, users, strict=True):
                tokens += len(paths[k])
                answer = _answer(teacher, paths[k])
                if answer is None:
                    histories[k] = None
                    skipped += 1
                    continue
                histories[k].extend([{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}])
                replies += 1
            index += 1
            print('WAVE', index, 'replies', replies, 'tokens', tokens, 'incomplete', skipped,
                  'session seconds', round(monotonic() - start, 1), flush=True)
        print('PAUSED', index, 'waves complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    _teach(args.root, args.work, stop)
