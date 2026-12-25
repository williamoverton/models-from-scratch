"""Compare actual post-training exposure with evaluation inputs, without scoring predictions.

Pass the saved checkpoints in parent-to-child order, from the initial warm-up to
one chosen leaf. Only the prefix actually consumed from each training plan counts.
"""

import argparse
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq
from assistant_panels import v3_cases
from dialogue_calls import panel as dialogues
from external_transfer import menus
from model_tokenizer.tokenizer import Tokenizer
from neighbour_panel import cases
from posttrain import _state
from support_score import panel as stories
from tool_calling.prepare_data import _sha256

# Ignore case, punctuation and formatting; also check variants with different numbers.
_WORD = re.compile(r'\w+')
_NUMBER = re.compile(r'\d+')


def _text(text):
    """Do not count changes in whitespace, capitalization or punctuation as novelty."""
    return ' '.join(_WORD.findall(text.casefold()))


def _question(text):
    """Remove style-only numeric instructions used by both school maths and the scorer."""
    return re.sub(r' (give just the number|give only the number|just the answer in digits|reply with a number only|'
                  r'respond with digits only|just the number please|number only|use a calculator for this|'
                  r'please use a tool|use a math tool|call a tool to work this out)$', '', _text(text))


def _evaluation(lab, independent):
    """Measure positive tools on real and synthetic panels; never train from these inputs."""
    for group, _, case in v3_cases():
        if group == 'v3':
            yield group, case
    for positive, _ in menus(lab):
        yield 'apigen', positive
    for _, original, _ in dialogues(lab):
        yield 'sgd', original
    for positive, _, _ in cases():
        yield 'novel_services', positive
    for task, _, variant, case in stories(lab):
        group = 'babi_' + variant if task.startswith('babi') else 'proofwriter'
        yield group, case
    if independent:
        from switch_score import _requests, _sealed

        tasks, problems = _sealed()
        for case, _ in _requests(tasks, True):
            yield 'independent_tools', case
        for problem, _ in problems:
            yield 'independent_facts', problem
    for part in ('train', 'test'):
        path = lab / f'external/svamp/data/{part}-00000-of-00001.parquet'
        for row in pq.read_table(path, columns=['Body', 'Question']).to_pylist():
            yield 'svamp_' + part, {'messages': [{'role': 'user', 'content': row['Body'] + ' ' + row['Question']}]}


def _keys(case):
    """Use all user turns up to the call, not a short fragment like 'yes'."""
    history = []
    for msg in case['messages']:
        if msg['role'] == 'user':
            history.append(_question(msg['content']))
        if 'tool_call' in msg:
            name = msg['tool_call']['name']
            tool = next(t for t in case['tools'] if t['name'] == name)
            yield 'offered', _text(name)
            yield 'called', _text(name)
            yield 'description', _text(tool['description'])
            break
    prompt = '\n'.join(history)
    yield 'prompt', prompt
    yield 'digits_masked', _NUMBER.sub('#', prompt)


def _scan(tokenizer, fields, rows):
    """Collect only known evaluation keys encountered in a stream of tokenized training records."""
    ids = tokenizer.control_token_ids
    markers = {ids['<TOOL>']: 'offered', ids['<TOOL_CALL>']: 'called', ids['<USER>']: 'prompt',
               ids['<DESCRIPTION>']: 'description'}
    controls = set(ids.values())
    hits = defaultdict(set)

    @lru_cache(maxsize=32768)
    def decode(key, tokens):
        """Short menu entries recur frequently in post-training."""
        text = tokenizer.decode(list(tokens))
        return _question(text) if key == 'prompt' else _text(text)

    for row in rows:
        tokens = row['tokens']
        turns = []
        kind = None
        start = 0
        for j, t in enumerate(tokens):
            if t not in controls:
                continue
            if kind is not None:
                value = decode(kind, tuple(tokens[start:j]))
                if kind == 'prompt':
                    turns.append(value)
                    value = '\n'.join(turns)
                    masked = _NUMBER.sub('#', value)
                    if masked in fields['digits_masked']:
                        hits['digits_masked'].add(masked)
                if value in fields[kind]:
                    hits[kind].add(value)
            kind = markers.get(t)
            if kind == 'called' and not row['loss_mask'][j]:
                kind = None
            start = j + 1
    return hits


def _consumed(stream, state):
    """Repeated draws count as exposure. Never scan unconsumed future batches."""
    for _ in range(state['step']):
        _, batch = json.loads(stream.readline())
        if len(batch) != state['identity']['batch']:
            raise ValueError('Training batch size changed')
        yield from batch
    if stream.tell() != state['position']:
        raise ValueError('Replay cursor does not agree with the checkpoint')


def audit(checkpoints, independent):
    """Bind every report to the exact chain, tokenizer, plans, offsets and final weights."""
    lab = checkpoints[-1].parents[1]
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    token_hash = _sha256(lab / 'base/tokenizer.json')
    base_hash = _sha256(lab / 'base/model.safetensors')
    groups = defaultdict(lambda: defaultdict(set))
    fields = defaultdict(set)
    examples = defaultdict(list)
    for group, case in _evaluation(lab, independent):
        keys = dict(_keys(case))
        examples[group].append(keys)
        for key, value in keys.items():
            groups[group][key].add(value)
            fields[key].add(value)
    total = 0
    parent = None
    found = defaultdict(set)
    chain = []
    for path in checkpoints:
        state = _state(path)
        identity = state['identity']
        total += state['step']
        plan = lab / f'{path.parent.name}.jsonl'
        if (identity['parent'] != parent or state['total'] != total or identity['plan'] != _sha256(plan)
                or identity['tokenizer'] != token_hash or identity['base'] != base_hash):
            raise ValueError(f'Broken lineage at {path}')
        with plan.open('rb') as stream:
            hits = _scan(tokenizer, fields, _consumed(stream, state))
        for kind, values in hits.items():
            found[kind].update(values)
        parent = _sha256(path)
        chain.append({'run': path.parent.name, 'updates': state['step'], 'sha256': parent,
                      'rows': state['step'] * identity['batch'], 'plan': identity['plan']})
        print('AUDITED', path.parent.name, total, 'updates', flush=True)
    counts = {group: {k: [len(values & found[k]), len(values)] for k, values in subset.items()}
              for group, subset in groups.items()}
    # Report row numbers, not question texts. Remove even digit-pattern and distractor
    # matches for a conservative sensitivity analysis on the original panel order.
    exclude = {g: [i for i, row in enumerate(rows) if any(v in found[k] for k, v in row.items())]
               for g, rows in examples.items()}
    prefix = 'lineage-final-' if independent else 'lineage-'
    dest = checkpoints[-1].with_name(prefix + checkpoints[-1].stem + '.json')
    with dest.open('x') as out:
        json.dump({'chain': chain, 'distinct_matches': counts, 'exclude': exclude}, out, indent=2)
    print('OVERLAP', dest, counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--independent', action='store_true', help='Include sealed inputs only after model selection')
    args = parser.parse_args()
    audit(args.checkpoints, args.independent)
