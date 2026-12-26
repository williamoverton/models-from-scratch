"""Post hoc: change observation presentation, never the frozen model or original application score.

uv run --locked python scripts/waltzer_assistant/result_shape.py CHECKPOINT
Run application_final.py first. No external tool is executed.
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from application_final import PANEL
from blind_applications import applications
from reply import reply
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _parts(result):
    """Read the simulated service protocol, preserving embedded colons in clock times."""
    entity, field = result.split(' | ', 1)
    key, value = field.split(': ', 1)
    return entity, key, value


def _formats(result, alternate):
    """Use only the supplied observation, not the expected text from the grading key."""
    entity, key, value = _parts(result)
    for current in (value, alternate):
        yield current, {'raw': f'{entity} | {key}: {current}', 'label': f'{key}: {current}',
                        'json': json.dumps({key: current}), 'value': current}


def _with_competitor(result, family, cases, alternate):
    """Keep one other field constant as both the requested value and its position change."""
    entity, key, value = _parts(result)
    # Prefer another field of the same record. Otherwise borrow from that service, not another domain.
    records = (_parts(c['result']) for c in cases if c['family'] == family and c['call'] is not None)
    candidates = (r for r in records if r[1] != key and r[2] not in (value, alternate))
    _, other_key, distractor = max(candidates, key=lambda item: item[0] == entity)
    other = f'{other_key}: {distractor}'
    for current in (value, alternate):
        field = f'{key}: {current}'
        yield current, distractor, {'first': f'{entity} | {field} | {other}', 'last': f'{entity} | {other} | {field}'}


def _diagnose(checkpoint, two_fields):
    """Only an exact original proposal unlocks a result; never supply the model a repaired action."""
    source = checkpoint.with_name(f'applications-{checkpoint.stem}.json')
    mode_name = 'fields' if two_fields else 'presentation'
    dest = checkpoint.with_name(f'{mode_name}-{checkpoint.stem}.json')
    original = json.loads(source.read_bytes())
    cases = list(applications())
    digest = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    if dest.exists() or digest != PANEL or digest != original['panel'] or _sha256(checkpoint) != original['sha256']:
        raise ValueError('Need an unused destination and matching application report, cases and checkpoint')
    # Change only the field value, using another value of that type from the same service.
    values = defaultdict(list)
    for case in cases:
        if case['call'] is not None:
            _, key, value = _parts(case['result'])
            values[case['family'], key].append(value)
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    runs, supplied = [], []
    for i, (case, row) in enumerate(zip(cases, original['rows'], strict=True)):
        user = {'role': 'user', 'content': case['prompt']}
        if not row['tool_needed']:
            if two_fields:
                continue
            # Keep the exact same user message, with an unrelated menu or no menu at all.
            other = next(c['tools'] for c in cases if c['family'] != case['family'])
            no_lookup = {'index': i, 'original': row['first'], 'target': case['answer']}
            for mode, tools in [('absent', []), ('unrelated', other)]:
                no_lookup[mode] = reply(model, tokenizer, {'tools': tools, 'messages': [user]}, spaced=True, limit=60)
            supplied.append(no_lookup)
            continue
        if not row['action_ok']:
            continue
        _, key, value = _parts(case['result'])
        alternate = next(v for v in values[case['family'], key] if v != value)
        if two_fields:
            records = _with_competitor(case['result'], case['family'], cases, alternate)
        else:
            records = ((v, None, formats) for v, formats in _formats(case['result'], alternate))
        for target, distractor, variants in records:
            outputs = {'index': i, 'target': target, 'changed': target != value}
            if two_fields:
                outputs['distractor'] = distractor
            for mode, text in variants.items():
                if mode == 'raw' and target == value:
                    outputs[mode] = row['answer']
                else:
                    history = [user, row['first'], {'role': 'tool', 'content': text}]
                    outputs[mode] = reply(model, tokenizer, {'tools': case['tools'], 'messages': history},
                                          spaced=True, limit=60)
            runs.append(outputs)
    with dest.open('x') as stream:
        json.dump({'sha256': original['sha256'], 'panel': digest, 'source': _sha256(source),
                   'observations': runs, 'supplied': supplied}, stream)
    print('PRESENTATION', dest, len(runs), len(supplied), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--two-fields', action='store_true', help='Change value and order with a second field present')
    args = parser.parse_args()
    _diagnose(args.checkpoint, args.two_fields)
