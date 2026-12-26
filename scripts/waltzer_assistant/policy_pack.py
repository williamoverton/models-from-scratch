"""Freeze prompts and rehearsal, never the student's trajectory. No CUDA or model forward.

uv run --locked --group distillation python scripts/waltzer_assistant/policy_pack.py \
    "$lab" "$pool" "$work/plan.jsonl" --steps 36000
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import chain, count
from pathlib import Path
from tempfile import NamedTemporaryFile

import cf_subtotal
import focus_binding
import policy_dialogue
import policy_lessons
import policy_reasoning
import policy_replay
import policy_sources
from cf_plan import _key, prefix
from distill_data import MAX_LENGTH, TEACHER, encode, exclusion_hash, exclusions
from distill_lfm import LFM3
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

LIMIT = 64
FORMAT = 'waltzer-live-3'


def reserved(lab, tokenizer):
    """Keep the dialogue, focus, tool-order and arithmetic comparisons out of both streams."""
    keys = exclusions(lab, tokenizer)
    panels = chain(focus_binding.order_panel(), cf_subtotal.cases())
    keys.update(_key(prefix(tokenizer, case)) for case in panels)
    return keys


def reference(episode, messages):
    """Compute the current target from the actual public conversation, never a future turn."""
    turn = episode['turns'][len(messages) // 2]
    row = {'id': episode['id'], 'messages': messages, 'answer': policy_lessons.target(turn, messages),
           'checked': turn.get('checked', True)}
    if 'plan' in turn:
        row['plan'] = turn['plan']
    return row


def _check(episode, tokenizer, teacher, held):
    """Validate every possible stopping point in both templates on reference histories."""
    messages = []
    longest = longest_reply = history_reserve = 0
    for turn in episode['turns']:
        messages.append({'role': 'user', 'content': turn['user']})
        row = reference(episode, messages)
        student = encode(tokenizer, row, held)
        if row['answer'] != turn['answer']:
            raise ValueError(f'Inconsistent reference: {row["id"]}')
        if student is None or len(student.prompt) + history_reserve + LIMIT > MAX_LENGTH:
            return None
        width = len(student.work) + len(student.reply)
        if width > LIMIT:
            return None
        # A sampled earlier reply can consume the whole allowance, not just its reference width.
        history_reserve += LIMIT - len(student.reply)
        rendered = teacher.render(row)
        if len(rendered.context) + len(rendered.answer) > MAX_LENGTH:
            return None
        longest = max(longest, len(student.prompt) + width)
        longest_reply = max(longest_reply, width)
        messages.append({'role': 'assistant', 'content': row['answer']})
    return longest, longest_reply


def _draw(name, stream, tokenizer, teacher, held, seen, rejected):
    """Redraw within the same stream. A different scripted answer is not a new conversation."""
    for _ in range(1000):
        item = next(stream, None)
        if item is None:
            raise ValueError(f'Ran out of eligible train-{name} examples. Use a smaller plan.')
        users = [turn['user'] for turn in item['turns']]
        key = sha256(json.dumps(users).encode()).digest()
        if key in seen:
            rejected['duplicate_requests'] += 1
            continue
        lengths = _check(item, tokenizer, teacher, held)
        if lengths is None:
            rejected['length_or_split'] += 1
            continue
        seen.add(key)
        return item, lengths
    raise ValueError(f'No eligible {name} example in 1,000 draws')


def prepare(lab: Path, pool: Path, path: Path, steps: int):
    """Publish four independent teaching streams and two tool or retention rows per update."""
    sidecar = path.with_suffix('.json')
    if path.suffix != '.jsonl' or path.exists() or sidecar.exists():
        raise ValueError('Use a new JSONL path with an unused sidecar')
    tokens = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(tokens)
    held = reserved(lab, tokenizer)
    streams, provenance = policy_sources.sources(pool)
    streams.update(practice=map(policy_lessons.episode, count()),
                   dialogue=map(policy_dialogue.episode, count()),
                   logic=map(policy_reasoning.episode, count()))
    schedule = policy_sources.schedule()
    teacher = LFM3()  # Tokenizer and verified snapshot only; no model weights loaded.
    families, depths, rejected = Counter(), Counter(), Counter()
    seen = set()
    longest = longest_review = longest_reply = 0
    exact = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent) as stream:
        for step, review in enumerate(policy_replay.batches(lab, tokenizer, held, steps)):
            episodes = []
            for name in ('practice', 'dialogue', 'logic', next(schedule)):
                item, (length, width) = _draw(name, streams[name], tokenizer, teacher, held, seen, rejected)
                episodes.append(item)
                exact += item['turns'][-1].get('checked', True)
                longest = max(longest, length)
                longest_reply = max(longest_reply, width)
                families[item['family']] += 1
                depths[len(item['turns'])] += 1
            longest_review = max(longest_review, *(len(row['tokens']) for row in review))
            stream.write(json.dumps({'episodes': episodes, 'review': review}, ensure_ascii=False,
                                    separators=(',', ':')) + '\n')
            if (step + 1) % 3000 == 0:
                print('Packed', step + 1, 'updates;', len(seen), 'distinct conversations', flush=True)
        stream.flush()
        metadata = {'format': FORMAT, 'steps': steps, 'sha256': _sha256(Path(stream.name)),
                    'tokenizer': _sha256(tokens), 'excluded': exclusion_hash(held), 'teacher': TEACHER,
                    'source': provenance, 'families': families, 'depths': depths, 'longest_reference': longest,
                    'exact_finals': exact, 'rejected': rejected, 'conversations': len(seen),
                    'longest_review': longest_review, 'longest_reply': longest_reply, 'limit': LIMIT,
                    'rehearsal': {name: _sha256(lab / f'{name}.jsonl') for name in policy_replay.SOURCES}}
        path.hardlink_to(stream.name)
    with sidecar.open('x') as out:
        json.dump(metadata, out, indent=2)
        out.write('\n')
    print('PREPARED', path, json.dumps(metadata), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('pool', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--steps', type=int, required=True, help='Capacity, in multiples of 24 updates')
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 24:
        parser.error('Plan capacity must be a positive multiple of 24')
    prepare(args.lab, args.pool, args.plan, args.steps)
