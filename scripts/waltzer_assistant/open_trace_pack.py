"""Convert one pinned public split into complete, native Waltzer SFT decisions.

uv run --locked python scripts/waltzer_assistant/open_trace_pack.py LAB ROOT tools --phase short --blocks 500
"""

import argparse
import json
from array import array
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median

import pyarrow.parquet as pq
from cf_plan import _checked, completion, lesson, prefix
from lesson_plan import Plan
from model_tokenizer import Tokenizer
from open_trace_records import iter_cases
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase

# Per twenty updates, with the two remaining slots for earlier assistant skills.
MIX = {'tools': 8, 'instructions': 5, 'chat': 3, 'smol_tools': 1, 'smol_if': 1}
CHAT = 'Nemotron-SFT-Instruction-Following-Chat-v4/data/'
SOURCES = {
    'tools': ('Nemotron-SFT-Agentic-v4/data/tool_calling.jsonl',
              'fd0594764bebf79e60887fbef08169e8b68912d66a46d3e1b622b47c57e6430e'),
    'instructions': (CHAT + 'multi_turn_instruction_following.jsonl',
                     '16ac6717811768440aab7917c4a6792662c01efc050c23d212561436cba26d76'),
    'chat': (CHAT + 'chat.jsonl', 'df325e53f5105602171071e5369386e70dd92ed435cecb4606f0ea8318f2c278'),
    'smol_tools': ('smoltalk2/SFT/smolagents_toolcalling_traces_think-00000-of-00001.parquet',
                   '7785c904fdaae971881bde732bd168db6d034ac60752f9396d51554a7267efe4'),
    'smol_if': ('smoltalk2/SFT/multi_turn_reasoning_if_think-00000-of-00001.parquet',
                '3319a3987192cd92eb72a3b1b44b61cb653c9e2f19335baf7dd377c6f574ada4'),
}


def records(path, digest, rng):
    """Check the upstream LFS hash and draw across the file, not just its first topic."""
    if path.suffix == '.parquet':
        if _sha256(path) != digest:
            raise ValueError(f'Unexpected file: {path}')
        with pq.ParquetFile(path) as data:
            for batch in data.iter_batches(512):
                yield from batch.to_pylist()
        return
    offsets = array('Q')
    checksum = sha256()
    position = 0
    with path.open('rb') as stream:
        for line in stream:
            checksum.update(line)
            offsets.append(position)
            position += len(line)
        if checksum.hexdigest() != digest:
            raise ValueError(f'Unexpected file: {path}')
        print('VERIFIED', path, len(offsets), flush=True)
        rng.shuffle(offsets)
        for offset in offsets:
            stream.seek(offset)
            yield json.loads(stream.readline())


def encode(tokenizer, case):
    """Teach only the current thought and following action, including both real stops."""
    controls = tokenizer.control_token_ids
    prompt = prefix(tokenizer, case)
    thought = tokenizer.encode(case['thought'])
    target = completion(tokenizer, case['target'])
    output = [controls['<THINK>'], *thought, controls['<END_THINK>'], *target]
    _checked(tokenizer, case, output)
    return lesson(prompt, output), len(thought)


def request_key(record):
    """Keep every decision and repeated copy of an opening request on the same side."""
    text = next((m['content'] for m in record['messages'] if m['role'] == 'user'), '')
    return sha256(' '.join(text.casefold().split()).encode()).digest()


def prepare(lab, root, source, phase, blocks):
    """Reserve whole requests, then teach short intact turns before the broader sample."""
    base = ToolBase.load(lab / 'base')
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    filename, digest = SOURCES[source]
    rng = Random(281226)
    goal = blocks * MIX[source]
    name = f'{root.name}-{phase}-{source}'
    stats = Counter()
    lengths = []
    development = set()
    counts = Counter()
    with ExitStack() as stack:
        panel = None
        if phase == 'short':
            panel = stack.enter_context((root / f'{source}-dev.jsonl').open('x'))
        plan = Plan(lab, name, stack)
        for record in records(root / 'sources' / filename, digest, rng):
            key = request_key(record)
            # Split before selecting a response. Sharing a source or a tool name is allowed.
            held = key[0] < 8
            if held:
                if panel is None or len(development) == 64 or key in development:
                    continue
            elif (key[0] < 64) != (phase == 'short') or len(lengths) == goal:
                continue
            stats['conversations'] += 1
            cases = list(iter_cases(source, record))
            if not cases:
                stats['no_compatible_decision'] += 1
                continue
            rng.shuffle(cases)
            if not held and phase == 'short':
                cases.sort(key=lambda c: len(c['thought']))
            for case in cases:
                case['task'] = source
                row, length = encode(tokenizer, case)
                if len(row['tokens']) > base.config.context_length + 1:
                    stats['over_context'] += 1
                    continue
                if held:
                    development.add(key)
                    print(json.dumps(dict(case, source=source, id=key.hex())), file=panel)
                    break
                kind = 'call' if 'tool_call' in case['target'] else 'reply'
                counts[kind] += 1
                plan.add(source + '_' + kind, [row])
                lengths.append(length)
                if len(lengths) % 5000 == 0:
                    print(source, phase, len(lengths), counts, flush=True)
                if phase == 'short' or len(lengths) == goal:
                    break
            if len(lengths) == goal and (panel is None or len(development) == 64):
                break
        if not lengths or (panel is not None and len(development) != 64):
            raise ValueError(f'Insufficient compatible {source} lessons: {stats}, dev={len(development)}')
        plan.finish()
    print('PREPARED', name, stats, counts, 'thought tokens', sum(lengths),
          'median', median(lengths), 'dev', len(development), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('source', choices=MIX)
    parser.add_argument('--phase', choices=('short', 'mixed'), required=True)
    parser.add_argument('--blocks', type=int, required=True)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error('Choose a positive number of twenty-update blocks')
    prepare(**vars(args))
