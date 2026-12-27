"""Freeze user requests and rehearsal. Neither model runs during preparation.

uv run --locked python scripts/waltzer_assistant/policy_pack.py \
    "$lab" datasets/waltzer-prompts "$work/plan.jsonl" --steps 36000
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import chain
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import cf_subtotal
import focus_binding
import policy_replay
from cf_plan import _key, prefix
from distill_data import MAX_LENGTH, TEACHER, exclusion_hash, exclusions
from model_tokenizer import Tokenizer
from policy_eval import CHATS
from tool_calling.prepare_data import _sha256

LIMIT = 64
DRAWS = 4
FORMAT = 'waltzer-live-prompts-1'


def reserved(lab, tokenizer):
    """Keep the dialogue, focus, tool-order and arithmetic comparisons out of training."""
    keys = exclusions(lab, tokenizer)
    panels = chain(focus_binding.order_panel(), cf_subtotal.cases())
    keys.update(_key(prefix(tokenizer, case)) for case in panels)
    for chat in CHATS:
        for text in chat:
            keys.add(_key(prefix(tokenizer, {'tools': [], 'messages': [{'role': 'user', 'content': text}]})))
    return keys


def _users(row, location):
    """Read a prompt list or a normal chat dataset, discarding every assistant answer."""
    if 'messages' in row:
        messages = row['messages']
        if row.get('tools') or any(m['role'] != ('user', 'assistant')[i % 2] for i, m in enumerate(messages)):
            raise ValueError(f'Expected alternating text chat without tools: {location}')
        users = [m['content'] for m in messages[::2]]
    elif 'prompt' in row:
        users = [row['prompt']]
    else:
        users = row.get('prompts')
    if not isinstance(users, list) or not users or any(not isinstance(s, str) or not s.strip() for s in users):
        raise ValueError(f'Expected nonempty user text: {location}')
    return users


def _dataset(source, tokenizer, held):
    """Reserve space for a full reply after every request, not the dataset's reference length."""
    paths = sorted(source.glob('*.jsonl')) if source.is_dir() else [source]
    seen, items, hashes, rejected = set(), [], {}, Counter()
    for path in paths:
        digest = sha256()
        with path.open('rb') as stream:
            for i, line in enumerate(stream, 1):
                digest.update(line)
                users = _users(json.loads(line), f'{path}:{i}')
                # These are data, not a way to inject either model's chat controls.
                if any('<' in s or 'CONTINUE_FINAL_MESSAGE_TAG' in s for s in users):
                    rejected['markup'] += 1
                    continue
                key = tuple(' '.join(s.split()).casefold() for s in users)
                if key in seen:
                    rejected['duplicate'] += 1
                    continue
                requests = [prefix(tokenizer, {'tools': [], 'messages': [{'role': 'user', 'content': s}]})
                            for s in users]
                if any(_key(request) in held for request in requests):
                    rejected['reserved'] += 1
                    continue
                if sum(len(request) + LIMIT for request in requests) > MAX_LENGTH:
                    rejected['length'] += 1
                    continue
                seen.add(key)
                items.append((path.stem, users))
        hashes[path.name] = digest.hexdigest()
    Random(20261227).shuffle(items)
    return items, hashes, rejected


def prepare(lab: Path, source: Path, path: Path, steps: int):
    """Draw four distinct conversations and two prior supervised rows per update."""
    sidecar = path.with_suffix('.json')
    if path.suffix != '.jsonl' or path.exists() or sidecar.exists():
        raise ValueError('Use a new JSONL path with an unused sidecar')
    tokens = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(tokens)
    held = reserved(lab, tokenizer)
    items, hashes, rejected = _dataset(source, tokenizer, held)
    if steps <= 0 or steps * DRAWS > len(items):
        raise ValueError(f'Choose 1..{len(items) // DRAWS} updates for {len(items)} eligible conversations')
    families, depths = Counter(), Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent) as stream:
        reviews = policy_replay.batches(lab, tokenizer, held)
        for step in range(steps):
            episodes = []
            for _ in range(DRAWS):
                name, users = items.pop()
                families[name] += 1
                depths[len(users)] += 1
                episodes.append(users)
            stream.write(json.dumps({'episodes': episodes, 'review': next(reviews)},
                                    ensure_ascii=False, separators=(',', ':')) + '\n')
        stream.flush()
        metadata = {'format': FORMAT, 'steps': steps, 'sha256': _sha256(Path(stream.name)),
                    'tokenizer': _sha256(tokens), 'excluded': exclusion_hash(held), 'teacher': TEACHER,
                    'source': hashes, 'families': families, 'depths': depths, 'rejected': rejected,
                    'conversations': families.total(), 'unused': len(items), 'limit': LIMIT,
                    'rehearsal': {name: _sha256(lab / f'{name}.jsonl') for name in policy_replay.SOURCES}}
        path.hardlink_to(stream.name)
    with sidecar.open('x') as out:
        json.dump(metadata, out, indent=2)
        out.write('\n')
    print('PREPARED', path, json.dumps(metadata), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('prompts', type=Path, help='Training JSONL file or directory of training JSONL files')
    parser.add_argument('plan', type=Path)
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    prepare(args.lab, args.prompts, args.plan, args.steps)
