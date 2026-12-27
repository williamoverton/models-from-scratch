"""Check real sampled answers and proposals on the original public regression panels.

uv run --locked python scripts/waltzer_assistant/conversation_retention.py \
    "$old_lab" "$parent" "$course/retention-parent.json"
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path

from assistant_panels import _public
from external_transfer import menus
from shared import decoding
from tool_calling import inference
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256


def cases(lab):
    """Interleave distinct validation passages and three presentations of each public menu."""
    groups = defaultdict(list)
    for task, case in _public(lab, 'validation'):
        name = 'boolq-' + case['messages'][1]['content'] if task == 'boolq' else task
        groups[name].append((case, case['execution']['references']))
    for i, (positive, absent) in enumerate(islice(menus(lab), 96)):
        for name, group in groups.items():
            case, refs = group[i]
            yield i, name, case['messages'][0], [], refs
        user, reply = positive['messages']
        tools = positive['tools']
        yield i, 'menu', user, tools, [reply['tool_call']]
        yield i, 'reverse', user, tools[::-1], [reply['tool_call']]
        yield i, 'absent', user, absent['tools'], []


def evaluate(lab, checkpoint, output, groups):
    """Keep the same seed across order swaps. No answer keys are sent to the model."""
    panel = list(cases(lab))
    identity = {'panel': sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
                'decoder': _sha256(Path(decoding.__file__)), 'assistant': _sha256(Path(inference.__file__)),
                'model': _sha256(checkpoint), 'evaluator': _sha256(Path(__file__))}
    report: dict = json.loads(output.read_bytes()) if output.exists() else {'identity': identity, 'rows': []}
    rows = report['rows']
    if report['identity'] != identity or any(row['group'] >= groups for row in rows):
        raise ValueError('Use the same model, panel, evaluator and at least as many groups to resume')
    counts = defaultdict(Counter)
    assistant = None
    for index, (group, task, user, tools, expected) in enumerate(panel):
        if group >= groups:
            break
        if index == len(rows):
            if assistant is None:
                assistant = Assistant.from_checkpoint(checkpoint)
            key = f'{group}:{user["content"]}'
            seed = int.from_bytes(sha256(key.encode()).digest()[:8], 'big')
            try:
                reply = assistant.reply([user], tools=tools, settings=ReplySettings(seed=seed))
            except (ValueError, FloatingPointError) as error:
                reply = {'error': str(error)}
            actual = reply.get('tool_call', reply.get('content'))
            # For missing tools count only a complete text response, not a malformed attempt.
            correct = actual in expected if expected else isinstance(actual, str) and bool(actual.strip())
            rows.append({'group': group, 'task': task, 'answer': actual, 'references': expected,
                         'error': reply.get('error'), 'correct': correct,
                         'thought': 'thinking' in reply or 'thinking_complete' in reply})
            temporary = output.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(report, ensure_ascii=False))
            temporary.replace(output)
        row = rows[index]
        # Keep the original strict score. Report superficial whitespace errors separately.
        extra = (not row['correct'] and isinstance(row['answer'], str)
                 and row['answer'].strip() in row['references'])
        counts[task].update(total=1, correct=int(row['correct']), failed=int(row['error'] is not None),
                            whitespace_only=int(extra), thought=int(row['thought']))
        if task == 'absent' and (group + 1) % 8 == 0:
            print('GROUPS', group + 1, {k: v['correct'] for k, v in counts.items()}, flush=True)
    print('RETENTION', checkpoint, {k: dict(v) for k, v in counts.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old_lab', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', type=int, default=32, help='One case per condition per group, up to 96')
    args = parser.parse_args()
    if not 1 <= args.groups <= 96 or args.checkpoint.name == 'latest.pt':
        parser.error('Choose 1–96 complete groups and a frozen checkpoint')
    evaluate(args.old_lab, args.checkpoint, args.output, args.groups)
