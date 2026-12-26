"""Freeze prompts and rehearsal, never the student's trajectory. No CUDA or model forward.

uv run --locked --group distillation python scripts/waltzer_assistant/policy_pack.py \
    "$lab" "$seeds" "$work/plan.jsonl" --steps 1200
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
import policy_lessons
import policy_replay
from cf_plan import _key, prefix
from distill_data import (
    MAX_LENGTH,
    TEACHER,
    encode,
    exclusion_hash,
    exclusions,
    read_seeds,
)
from distill_lfm import LFM3
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

LIMIT = 64
FORMAT = 'waltzer-live-1'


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
           'checked': episode['family'] != 'natural'}
    if 'plan' in turn:
        row['plan'] = turn['plan']
    return row


def _short_requests(path, tokenizer, held, steps, expected):
    """Retain ordinary short single-turn requests from the private filtered training pool."""
    digest = sha256()
    requests = []
    for row in read_seeds(path, digest):
        if row['family'] not in ('chat', 'format') or len(row['messages']) != 1:
            continue
        turn = encode(tokenizer, row, held)
        if turn is not None and len(turn.prompt) <= 100 and len(turn.reply) <= 40:
            requests.append({'id': row['id'], 'family': 'natural', 'turns': [
                {'user': row['messages'][0]['content'], 'answer': row['answer']}]})
    if digest.hexdigest() != expected:
        raise ValueError('The source lessons do not match their recorded digest')
    if len(requests) < steps // 4:
        raise ValueError(f'Need {steps // 4} short requests; only {len(requests)} eligible. Export more seeds.')
    return iter(requests), digest.hexdigest()


def _check(episode, tokenizer, teacher, held):
    """Validate every possible stopping point in both templates on reference histories."""
    messages = []
    longest = longest_reply = history_reserve = 0
    for turn in episode['turns']:
        messages.append({'role': 'user', 'content': turn['user']})
        row = reference(episode, messages)
        student = encode(tokenizer, row, held)
        if student is None or row['answer'] != turn['answer']:
            raise ValueError(f'Invalid, reserved or oversized conversation: {row["id"]}')
        width = len(student.work) + len(student.reply)
        if width > LIMIT or len(student.prompt) + history_reserve + LIMIT > MAX_LENGTH:
            raise ValueError(f'Rollout budget too small for {row["id"]}: {width} output tokens')
        # A sampled earlier reply can consume the whole allowance, not just its reference width.
        history_reserve += LIMIT - len(student.reply)
        teacher.render(row)
        longest = max(longest, len(student.prompt) + width)
        longest_reply = max(longest_reply, width)
        messages.append({'role': 'assistant', 'content': row['answer']})
    return _key(student.prompt), longest, longest_reply


def prepare(lab: Path, seeds: Path, path: Path, steps: int):
    """Publish a create-only, hash-bound sequence of three episodes and three reviews per step."""
    sidecar = path.with_suffix('.json')
    if path.suffix != '.jsonl' or path.exists() or sidecar.exists():
        raise ValueError('Use a new JSONL path with an unused sidecar')
    tokens = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(tokens)
    source = json.loads(seeds.with_suffix('.json').read_bytes())
    if source['tokenizer'] != _sha256(tokens) or source['excluded_sha256'] != exclusion_hash(exclusions(lab, tokenizer)):
        raise ValueError('The seed export must use this tokenizer and the original evaluation split')
    held = reserved(lab, tokenizer)
    natural, seed_digest = _short_requests(seeds, tokenizer, held, steps, source['sha256'])
    teacher = LFM3()  # Tokenizer and verified snapshot only; no model weights loaded.
    scripted = map(policy_lessons.episode, count())
    families, depths = Counter(), Counter()
    indices, seen = set(), set()
    longest = longest_review = longest_reply = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent) as stream:
        for step, review in enumerate(policy_replay.batches(lab, tokenizer, held, steps)):
            episodes = []
            for i in range(3):
                source = natural if (3 * step + i) % 12 == 11 else scripted
                for item in source:
                    key, length, width = _check(item, tokenizer, teacher, held)
                    if key not in seen:
                        break
                else:
                    raise ValueError('Not enough short, unique training requests for this plan')
                if item['id'] in indices:
                    raise ValueError('Duplicate episode identity')
                indices.add(item['id'])
                seen.add(key)
                episodes.append(item)
                longest = max(longest, length)
                longest_reply = max(longest_reply, width)
                families[item['family']] += 1
                depths[len(item['turns'])] += 1
            longest_review = max(longest_review, *(len(row['tokens']) for row in review))
            stream.write(json.dumps({'episodes': episodes, 'review': review}, ensure_ascii=False) + '\n')
        stream.flush()
        metadata = {'format': FORMAT, 'steps': steps, 'sha256': _sha256(Path(stream.name)),
                    'tokenizer': _sha256(tokens), 'excluded': exclusion_hash(held), 'teacher': TEACHER,
                    'source': seed_digest, 'families': families, 'depths': depths, 'longest_reference': longest,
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
    parser.add_argument('seeds', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--steps', type=int, required=True, help='Capacity, in multiples of twelve updates')
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 12:
        parser.error('Plan capacity must be a positive multiple of twelve')
    prepare(args.lab, args.seeds, args.plan, args.steps)
