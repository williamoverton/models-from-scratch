"""Free-run the sealed applications panel. Use only after selecting the assistant.

uv run --locked python scripts/waltzer_assistant/application_final.py "$checkpoint" --spaced
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from blind_applications import applications
from reply import reply
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

PANEL = 'a96cd864c222f2e27cc8f719bebc801eff18cd09d8fc496b6669b35c66e70edb'


def rollout(model, tokenizer, example, spaced):
    """No live tools. Withhold even the stored result if the assistant proposes a wrong call."""
    history = [{'role': 'user', 'content': example['prompt']}]
    request = {'tools': example['tools'], 'messages': history}
    first = reply(model, tokenizer, request, spaced=spaced, limit=60)
    expected = example['call']
    if expected is None:
        action_ok = 'content' in first
        answer = first
    else:
        action_ok = first.get('tool_call') == expected
        answer = {}
        if action_ok:
            history.extend([first, {'role': 'tool', 'content': example['result']}])
            answer = reply(model, tokenizer, request, spaced=spaced, limit=60)
    return {'family': example['family'], 'pair': example['pair'], 'tool_needed': expected is not None,
            'action_ok': action_ok, 'first': first, 'answer': answer,
            'ok': action_ok and answer.get('content', '').strip() == example['answer']}


def run(checkpoint, spaced):
    """Report successes on both sides of a change, counting all stopped or invalid attempts."""
    cases = list(applications())
    if sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest() != PANEL:
        raise ValueError('The independent panel changed')
    path = checkpoint.with_name(f'applications-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    model, tokenizer = load_assistant(checkpoint.parent.parent, checkpoint)
    rows = [rollout(model, tokenizer, case, spaced) for case in cases]
    pairs = defaultdict(list)
    for r in rows:
        pairs[r['family'], r['pair']].append(r['ok'])
    with path.open('x') as stream:
        json.dump({'panel': PANEL, 'sha256': _sha256(checkpoint), 'spaced': spaced, 'rows': rows}, stream)
    for needed in (True, False):
        group = [r for r in rows if r['tool_needed'] == needed]
        print('Tool needed:', needed, 'actions', sum(r['action_ok'] for r in group),
              'end-to-end', sum(r['ok'] for r in group), 'out of', len(group))
    print('APPLICATIONS', path, 'matched pairs', sum(map(all, pairs.values())), '/', len(pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--spaced', action='store_true')
    args = parser.parse_args()
    run(args.checkpoint, args.spaced)
