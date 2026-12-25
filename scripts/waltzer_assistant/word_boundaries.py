"""Change the spelling of field boundaries, not the tokenizer, actions or lesson order.

uv run --locked python scripts/waltzer_assistant/word_boundaries.py "$lab" reason words
Use --spaced with score_assistant.py on a copy trained with this representation.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from lesson_plan import Plan
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256


def spaced_case(case):
    """Open user text and each argument with a space. Names, roles and expected replies stay intact."""
    messages = []
    for msg in case['messages']:
        if msg['role'] == 'user':
            msg = {**msg, 'content': ' ' + msg['content']}
        elif 'tool_call' in msg:
            call = msg['tool_call']
            msg = {**msg, 'tool_call': {**call, 'arguments': [' ' + v for v in call['arguments']]}}
        messages.append(msg)
    return {**case, 'messages': messages}


def spaced_row(tokenizer, family, row, stats):
    """Re-encode complete fields. Never add a role or include a masked token in the loss."""
    ids = tokenizer.control_token_ids
    original = row['tokens']
    mask = row['loss_mask']
    tokens, targets = [], []
    start = 0
    for i, marker in enumerate(original):
        if marker not in (ids['<USER>'], ids['<ASSISTANT>'], ids['<DELIMETER>']):
            continue
        if marker == ids['<DELIMETER>'] and not mask[i]:
            continue  # Parameter declarations keep their original serialization.
        end = i + 1
        while end < len(original) and original[end] in tokenizer.vocabulary:
            end += 1
        if marker == ids['<ASSISTANT>']:
            if i + 1 == end or family not in ('ground', 'tracking', 'short', 'state', 'ropes', 'quartz'):
                continue
            # Keep literal label contracts byte-exact; space free answers and copied spans.
            text = tokenizer.decode(original[i + 1:end])
            if (family == 'short' and not text.endswith('.')) or text == 'UNKNOWN':
                continue
            stats['answers'] += 1
        else:
            text = tokenizer.decode(original[i + 1:end])
            stats['users' if marker == ids['<USER>'] else 'arguments'] += 1
        encoded = tokenizer.encode(' ' + text)
        if tokenizer.decode(encoded)[1:] != text or tokenizer.encode(text) != original[i + 1:end]:
            raise ValueError('Non-reversible field encoding')
        tokens.extend(original[start:i + 1])
        targets.extend(mask[start:i + 1])
        tokens.extend(encoded)
        targets.extend([mask[i + 1] if end > i + 1 else mask[i]] * len(encoded))
        start = end
    tokens.extend(original[start:])
    targets.extend(mask[start:])
    return {'tokens': tokens, 'loss_mask': targets}


def prepare(lab, source, destination):
    """Convert an immutable draw sequence and retain its original sidecar separately."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    path = lab / f'{source}.jsonl'
    info = json.loads(path.with_suffix('.json').read_bytes())
    if _sha256(path) != info['sha256'] or _sha256(lab / 'base/tokenizer.json') != info['tokenizer']:
        raise ValueError('Changed training plan or tokenizer')
    stats = Counter()
    with ExitStack() as stack, path.open() as stream:
        plan = Plan(lab, destination, stack)
        for name, batch in map(json.loads, stream):
            plan.add(name, [spaced_row(tokenizer, name, row, stats) for row in batch])
        plan.finish()
    print('Boundary changes', stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('source')
    parser.add_argument('destination')
    args = parser.parse_args()
    prepare(args.lab, args.source, args.destination)
