"""Use Waltzer's own question and proposed call for a complete, inert development dialogue.

uv run --locked python scripts/waltzer_assistant/clarification_score.py "$checkpoint"
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

from assistant_panels import NUMBER, tool_lessons
from reply import reply
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def records():
    """Recombine both halves of each withheld-field pair. Do not expose reference replies."""
    rng = Random(663)
    for index in range(0, 96, 2):
        pair = [tool_lessons.lesson('validation', 'decline', index + side) for side in range(2)]
        if ':clarify:' not in pair[0]['execution']['task_id']:
            continue
        metric = pair[0]['execution']['schema_id'].split(':')[-1]
        # Each question gives precisely the piece of information the other one needs.
        fields = {}
        for case in pair:
            text = case['messages'][0]['content']
            entry = re.search(r'\bfor (.*?)[,?]', text, re.IGNORECASE)[1]
            key, value = entry.split(' ', 1)
            fields[key] = value
        for case, present in zip(pair, fields, strict=True):
            tools = case['tools']
            op, = [item for item in tools if f'the {metric} by ' in item['description']]
            other, = fields.keys() - {present}
            user = case['messages'][0]
            narrow = [{**t, 'parameters': [present], 'description': t['description'].split(' by ')[0] + f' by {present}.'}
                      for t in tools]
            direct = {'name': op['name'], 'arguments': [fields[present]]}
            full = {'name': op['name'], 'arguments': [fields[k] for k in op['parameters']]}
            yield user, tools, narrow, other, fields[other], direct, full, str(rng.randint(10, 98))


def assess(model, tokenizer):
    """Give a bare missing value only after a valid question, and a recorded result only after an exact call."""
    def turn(tools, *history):
        """Decode in the same one-request-at-a-time path as the interactive client."""
        return reply(model, tokenizer, {'tools': tools, 'messages': list(history)}, spaced=True, limit=52)

    for user, menu, narrow, missing, value, direct, full, result in records():
        enough = turn(narrow, user)
        ask = turn(menu, user)
        text = ask.get('content', '')
        keys = set(menu[0]['parameters'])
        asked = '?' in text and keys.intersection(re.findall(r'\w+', text.lower())) == {missing}
        row = {'missing': missing, 'sufficient': enough.get('tool_call') == direct, 'asked': asked,
               'question': text, 'guessed': 'tool_call' in ask, 'malformed': 'error' in ask,
               'resolved': False, 'complete': False}
        if asked:
            followup = {'role': 'user', 'content': value}
            proposal = turn(menu, user, ask, followup)
            row['resolved'] = proposal.get('tool_call') == full
            if row['resolved']:
                supplied = {'role': 'tool', 'content': result}
                answer = turn(menu, user, ask, followup, proposal, supplied)
                row['complete'] = NUMBER.findall(answer.get('content', '')) == [result]
        row['paired'] = row['complete'] and row['sufficient']
        yield row


def run(checkpoint):
    """Persist separate first-turn, follow-up, response and paired outcomes."""
    path = checkpoint.with_name(f'clarification-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    rows = list(assess(*load_assistant(checkpoint.parents[1], checkpoint)))
    with path.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'rows': rows}, stream)
    print('CLARIFICATION', path, len(rows), Counter(k for r in rows for k, v in r.items() if v is True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    run(parser.parse_args().checkpoint)
