"""Development-only first calls on familiar tools with fresh arguments."""

from collections import Counter
import json
from pathlib import Path
from random import Random

import torch

from adapt import SETTINGS
from tool_calling.prepare_data import _sha256


def _declaration(row):
    """Identify the first bundled action exactly as declared in this catalog."""
    schema = row['execution']['schema_id']
    messages = row['messages']
    if (schema.startswith(('probe/', 'stack-exchange/')) or len(messages) < 2
            or messages[0]['role'] != 'user' or messages[1]['role'] != 'assistant'
            or not messages[1].get('tool_call')):
        return None
    name = messages[1]['tool_call']['name']
    tool = next(t for t in row['tools'] if t['name'] == name)
    return schema, name, tool['description'], tuple(tool['parameters'])


def familiar_tools(data: Path, steps: int, cursor: torch.Tensor) -> tuple[list[dict], dict]:
    """Replay the CPU sampler and sample unused requests without dispatching calls."""
    stats = json.loads((data / 'manifest.json').read_bytes())['splits']['train']
    path = data / 'structured' / 'train.jsonl'
    if _sha256(path) != stats['structured_sha256']:
        raise ValueError('Structured training data does not match the manifest')
    generator = torch.Generator().manual_seed(SETTINGS.seed)
    draws = torch.randint(stats['records'], (steps, SETTINGS.batch_size), generator=generator)
    if not torch.equal(generator.get_state(), cursor.cpu()):
        raise ValueError('Replayed training draws do not match the checkpoint cursor')
    seen = set(draws.flatten().tolist())

    counts = Counter()
    names, requests, arguments, values = set(), set(), set(), set()
    with path.open('rb') as source:
        for index, line in enumerate(source):
            if index not in seen:
                continue
            row = json.loads(line)
            names.update(tool['name'] for tool in row['tools'])
            for message in row['messages']:
                if message['role'] == 'user':
                    requests.add(message['content'])
                if call := message.get('tool_call'):
                    arguments.add(tuple(sorted(call['arguments'])))
                    values.update(call['arguments'])
            if declaration := _declaration(row):
                counts[declaration] += 1

    # Reservoir sampling keeps only the capped sample in memory. Deduplicate before the cap.
    rng = Random(SETTINGS.seed)
    sample = []
    eligible = 0
    with path.open('rb') as source:
        for index, line in enumerate(source):
            if index in seen:
                continue
            row = json.loads(line)
            tools = row['tools']
            if len(tools) < 2 or any(tool['name'] not in names for tool in tools):
                continue
            exposure = counts[_declaration(row)]
            if exposure < 4:
                continue
            messages = row['messages'][:2]
            request = messages[0]['content']
            args = tuple(sorted(messages[1]['tool_call']['arguments']))
            if request in requests or args in arguments or all(arg in values for arg in args):
                continue
            requests.add(request)
            arguments.add(args)
            eligible += 1
            slot = eligible - 1 if eligible <= 256 else rng.randrange(eligible)
            if slot >= 256:
                continue
            execution = {key: row['execution'][key] for key in ('schema_id', 'task_id')}
            case = {'tools': tools, 'messages': messages, 'execution': execution}
            if slot == len(sample):
                sample.append((index, exposure, case))
            else:
                sample[slot] = (index, exposure, case)

    cases = [case for _, _, case in sample]
    return cases, {
        'indices': [index for index, _, _ in sample],
        'exposures': [count for _, count, _ in sample],
        'draws': draws.numel(), 'unique_draws': len(seen),
        'schemas': len({case['execution']['schema_id'] for case in cases}),
        'eligible': eligible,
    }
