"""Measure independent routing decisions and closed-loop offline conversations.

uv run --locked python scripts/waltzer_assistant/cf_route_score.py "$fork" routing CHECKPOINT ...
Use sealed and language only after selecting a checkpoint. Never dispatch a proposal.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from rollouts import observation, predict
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _panel(suite):
    """Do not construct either independent panel while tuning on development data."""
    if suite == 'routing':
        from cf_route import development as cases
    elif suite == 'sealed':
        from cf_route_sealed import cases
    else:
        from cf_route_language import cases
    return list(cases())


def _strategy(case, turn):
    """Credit choosing a strategy separately from getting the final answer right."""
    row = observation(case, turn)
    text = turn.response.get('content', '').strip()
    if 'tool_call' in case['target']:
        expected = 'call'
    elif case['task'] in ('ask', 'decline'):
        expected = case['task']
    elif case['task'] == 'two' or 'plan' in case:
        expected = 'think'
    else:
        expected = 'answer'
    if not row['valid']:
        action = 'invalid'
    elif row['planned']:
        action = 'think'
    elif row['called']:
        action = 'call'
    elif text.endswith('?'):
        action = 'ask'
    elif text == 'UNAVAILABLE':
        action = 'decline'
    else:
        action = 'answer'
    if expected == 'ask':
        # Permit paraphrases only for this diagnostic, not in strict dialogue scores.
        keys = {key for tool in case['tools'] for key in tool['parameters']}
        words = set(re.findall(r'\w+', text.lower()))
        row['field_question'] = action == 'ask' and keys & words == {case['missing']}
    row.update(expected=expected, action=action, routed=action == expected)
    return row


def _episodes(model, tokenizer, groups):
    """Only reveal the missing value after the right question, and facts after the right call."""
    sessions, next_turns, pending, results = {}, [], [], []
    for pair, group in groups.items():
        tasks = {case['task']: (case, row) for case, row in group}
        if 'call' not in tasks:
            continue
        call, proposal = tasks['call']
        ask, question = tasks['ask']
        session = {'request': proposal['ok'], 'question': question['ok'], 'resolved': False,
                   'straight': False, 'clarified': False}
        sessions[pair] = session
        if proposal['ok']:
            results.append((pair, 'straight', call['messages'] + [proposal['reply']], call))
        if question['ok']:
            history = [*ask['messages'], question['reply'], {'role': 'user', 'content': ask['supply']}]
            next_turns.append({'tools': ask['tools'], 'messages': history})
            pending.append((pair, history, call))

    proposals = predict(model, tokenizer, next_turns)
    for (pair, history, call), turn in zip(pending, proposals, strict=True):
        sessions[pair]['next'] = turn.response
        if turn.response == call['target']:
            sessions[pair]['resolved'] = True
            results.append((pair, 'clarified', [*history, turn.response], call))
    requests = [{'tools': call['tools'], 'messages': [*history, {'role': 'tool', 'content': call['result']}]}
                for _, _, history, call in results]
    for (pair, branch, _, call), turn in zip(results, predict(model, tokenizer, requests), strict=True):
        sessions[pair][branch] = turn.response == {'role': 'assistant', 'content': call['answer']}
        sessions[pair][branch + '_reply'] = turn.response
        sessions[pair][branch + '_planned'] = bool(turn.visible_start)
    for session in sessions.values():
        session['both'] = session['straight'] and session['clarified']
    return sessions


def _score(lab, checkpoint, suite, cases):
    """Store only public answers, strategy labels and checksums for reproducible comparisons."""
    name = f'{checkpoint.parent.name}-{checkpoint.stem}'
    dest = lab / 'reports' / f'{suite}-{name}.json'
    if checkpoint.name == 'latest.pt' or dest.exists():
        raise ValueError(f'Use a new immutable checkpoint: {dest}')
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    groups = defaultdict(list)
    rows = []
    for case, turn in zip(cases, predict(model, tokenizer, cases), strict=True):
        row = _strategy(case, turn)
        rows.append(row)
        groups[case['pair']].append((case, row))
    sessions = _episodes(model, tokenizer, groups)
    complete = sum(all(row['ok'] for _, row in group) for group in groups.values())
    total = Counter(n=len(rows), groups=len(groups), complete=complete, episodes=len(sessions))
    for row in rows:
        total.update({k: row[k] for k in ('ok', 'valid', 'routed', 'planned', 'tokens')})
    for session in sessions.values():
        total.update({k: session[k] for k in ('request', 'question', 'resolved', 'straight', 'clarified', 'both')})
    digest = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    report = {'sha256': _sha256(checkpoint), 'panel': digest, 'total': total, 'rows': rows, 'sessions': sessions}
    dest.parent.mkdir(exist_ok=True)
    with dest.open('x') as stream:
        json.dump(report, stream)
    print('ROUTES', suite, name, dict(total), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('suite', choices=('routing', 'sealed', 'language'))
    parser.add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    dataset = _panel(args.suite)
    for path in args.checkpoints:
        _score(args.lab, path, args.suite, dataset)
