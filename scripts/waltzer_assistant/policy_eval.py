"""Check reading transfer and inspect real dialogue without grading prose by exact wording.

uv run --locked python scripts/waltzer_assistant/policy_eval.py "$pool" "$parent" "$child"
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from assistant_panels import _public
from rollouts import predict
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

# Qualitative development examples. Don't assign a score to a plausible paraphrase.
CHATS = (
    ("Hi, my name is Will. My sister is Jo. Which of us are you talking to?",
     "What was my sister's name?", "What's my name, then?"),
    ('I have a cow and a parrot. Which one gives milk, and which one lays eggs?',
     'If I wanted to bake an omelette, which animal could help me? Why?'),
    ('A customer said: “The food was great but it took two hours to arrive.” What did they like?',
     'Did they like the wait? Answer YES or NO only.', 'What evidence did you use?'),
    ('The train departs at 6 pm. It takes two hours to walk to the station. Can I leave at 5 pm? Why?',
     'What if the train now leaves at 9 pm?'),
    ('A red parcel is for Pat and a blue one is for Mo. Who should get the blue parcel?',
     'How many minutes are in an hour?', 'Back to the deliveries: which colour is for Pat?'),
    ('Write a notice that the pool is closed for repairs until Friday.',
     'Actually it reopens on Sunday. Keep the reason, but do not mention Friday.'),
    ('I own a notebook and let Kim use it for the afternoon. Who owns it now?',
     'If I later give it to Kim as a birthday present, who owns it then?'),
    ('The library shuts at 6. The notice says nothing about when it opens. When does it open?',
     'I found a second sign: open from 10. What are the opening hours?'),
)


def _reading(model, tokenizer, panel):
    """Use validation passages absent from the source training pool. Accept every listed span."""
    requests = [{'tools': [], 'messages': case['messages'][:1]} for _, case in panel]
    counts = defaultdict(Counter)
    results = []
    for (task, case), turn in zip(panel, predict(model, tokenizer, requests), strict=True):
        expected = case['messages'][1]['content']
        allowed = case['execution']['references']
        actual = turn.response.get('content')
        group = f'boolq-{expected}' if task == 'boolq' else task
        exact = actual in allowed
        counts[group].update(n=1, exact=int(exact), unknown=int(actual == 'UNKNOWN'),
                             invalid=int(not actual or not actual.strip()))
        results.append({'group': group, 'id': case['execution']['source_id'], 'expected': allowed,
                        'answer': actual, 'exact': exact})
    return dict(counts), results


def _conversations(model, tokenizer):
    """Keep the student's actual history, and end a conversation at the first missing reply."""
    histories = [[] for _ in CHATS]
    active = list(range(len(CHATS)))
    while active:
        requests = []
        for i in active:
            history = histories[i]
            history.append({'role': 'user', 'content': CHATS[i][len(history) // 2]})
            requests.append({'tools': [], 'messages': history})
        following = []
        for i, turn in zip(active, predict(model, tokenizer, requests), strict=True):
            text = turn.response.get('content')
            histories[i].append({'role': 'assistant', 'content': text})
            if text and text.strip() and len(histories[i]) // 2 < len(CHATS[i]):
                following.append(i)
        active = following
    return histories


def compare(pool, checkpoints):
    """Reuse a report only for the same frozen weights, questions and evaluator."""
    if pool.name != 'pool':
        raise ValueError('Pass the original assistant lab’s pool/ directory')
    panel = list(_public(pool.parent, 'validation'))
    digest = sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest()
    evaluator = _sha256(Path(__file__))
    for path in checkpoints:
        if path.name == 'latest.pt':
            raise ValueError('Use a frozen step-N.pt, not the recovery checkpoint')
        lab = path.parents[1]
        identity = {'sha256': _sha256(path), 'panel': digest, 'evaluator': evaluator}
        dest = lab / 'reports' / f'policy-dev-{path.parent.name}-{path.stem}.json'
        if dest.exists():
            report = json.loads(dest.read_bytes())
            if report['identity'] != identity:
                raise ValueError(f'Checkpoint, panel or evaluator changed: {dest}')
        else:
            model, tokenizer = load_assistant(lab, path)
            counts, results = _reading(model, tokenizer, panel)
            report = {'identity': identity, 'counts': counts, 'rows': results,
                      'chats': _conversations(model, tokenizer)}
            del model
            dest.parent.mkdir(exist_ok=True)
            with dest.open('x') as out:
                json.dump(report, out, ensure_ascii=False, indent=2)
        print('READING', dest, json.dumps(report['counts']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', type=Path)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    compare(args.pool, args.checkpoints)
