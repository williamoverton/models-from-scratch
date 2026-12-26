"""Compare matched teacher paraphrases, then vary only the requested output contract.

uv run --locked python scripts/waltzer_assistant/focus_formats.py "$fork" prepare
uv run --locked python scripts/waltzer_assistant/focus_formats.py "$fork" score CHECKPOINT ...
The format diagnostic reuses an older, already scored panel. It is not confirmation.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from random import Random

import cf_route_language
import focus_motion
import focus_opinions
import focus_recall
from cf_plan import _key, prefix
from cf_route import _batch, _subtotal, _text
from cf_route_score import _score
from focus_panel import held_out
from focus_plan import NUMBERS, replay
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer


def _contract(case, style, cue):
    """Modify the request, not a later tool observation. Preserve the mathematical target."""
    question, *history = case['messages']
    value = case['target']['content']
    answer = {'plain': value, 'digits': value, 'label': f'Count: {value}', 'json': '{"count":' + value + '}'}
    return {**case, 'messages': [{**question, 'content': question['content'] + cue}, *history],
            'target': _text(answer[style])}


def diagnostic():
    """Compare four formulations of the same request, from two different speakers."""
    cues = {'plain': '', 'digits': ' Just the number.', 'label': ' Use the form Count: N and no other text.',
            'json': ' Return only compact JSON like {"count":N} with N replaced by the number.'}
    for idx, case in enumerate(cf_route_language.cases()):
        for style, cue in cues.items():
            row = _contract(case, style, cue)
            yield {**row, 'task': f'{case["task"]}_{style}', 'pair': f'{case["pair"]}-{idx % BATCH}'}


def _motion(index, *, varied, mix):
    """One fixed account, two sources of evidence and three distinct requested moments."""
    rng = Random(f'format:{index}')
    s, a, b = rng.choice(NUMBERS)
    x, y = rng.choice((a, -a)), rng.choice((b, -b))
    story, questions = focus_motion.story(index, initial=s, x=x, y=y, varied=varied)
    name = rng.choice(('notes', 'read_notes', 'get_log', 'journal', 'record'))
    tools = [{'name': name, 'description': 'Read the daily report.', 'parameters': []}]
    call = {'role': 'assistant', 'tool_call': {'name': name, 'arguments': []}}
    tasks, answers = ('initial', 'intermediate', 'final'), (s, s + x, s + x + y)
    cues = {'plain': '', 'digits': rng.choice((' Just the number.', ' Digits only.', ' Give me the count alone.')),
            'label': rng.choice((' Answer as Count: N.', ' Write Count: followed by a space and the number.')),
            'json': rng.choice((' Reply with {"count":N} only. Replace N with the answer.',
                                ' Give compact JSON in this format: {"count":N}.'))}
    rows = []
    for task, question, value in zip(tasks, questions, answers, strict=True):
        # Use the same random draw in both arms. Only 40% change to a structured answer.
        style = rng.choice(('plain', 'digits', 'digits', 'label', 'json'))
        if not mix and style in ('label', 'json'):
            style = 'digits'
        for observation in (False, True):
            if observation:
                history = [{'role': 'user', 'content': question}, call, {'role': 'tool', 'content': story}]
            else:
                history = [{'role': 'user', 'content': f'{story} {question}'}]
            case = {'task': task, 'pair': f'motion-{index}', 'tools': tools, 'messages': history,
                    'target': _text(value)}
            if task == 'final':
                case['plan'] = _subtotal(s, x, y)
            rows.append(_contract(case, style, cues[style]))
    return rows


def variants(family, index):
    """Keep all facts, questions' intended semantics and answers aligned across teachers."""
    if family == 'motion':
        return (_motion(index, varied=False, mix=False), _motion(index, varied=True, mix=False),
                _motion(index, varied=True, mix=True))
    generate = focus_opinions.group if family == 'opinions' else focus_recall.group
    ordinary = generate(index, varied=True)
    return generate(index, varied=False), ordinary, ordinary


def prepare(lab):
    """Compare 3,600 new batches with 2,400 matched rehearsal updates in each arm."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    held = held_out(lab)
    held.update(_key(prefix(tokenizer, c)) for c in diagnostic())
    sources = [replay(lab, tokenizer, held, name, first, size) for name, first, size in (
        ('focus-many', 1500, 1200), ('route-shuffle', 4250, 600), ('broad-direct', 18470, 600))]
    labels = [{}, {}, {}]
    formats = Counter()
    rng = Random(136)
    with ExitStack() as stack:
        arms = [Plan(lab, 'focus-' + name, stack) for name in ('compact', 'teacher', 'format')]
        for block in range(100):
            schedule = []
            for family, count in (('opinions', 9), ('recall', 9), ('motion', 18)):
                examples = []
                for i in range(count * block, count * (block + 1)):
                    groups = variants(family, i)
                    for compact, teacher, structured in zip(*groups, strict=True):
                        if (compact['target'] != teacher['target'] or compact.get('plan') != teacher.get('plan')
                                or compact['task'] != teacher['task']):
                            raise ValueError('Teacher changed a label')
                        if family == 'motion':
                            value = structured['target']['content']
                            formats['digits' if value.isdigit() else 'json' if value.startswith('{') else 'label'] += 1
                    batches = [_batch(tokenizer, group, held, seen)[1]
                               for group, seen in zip(groups, labels, strict=True)]
                    examples.extend(zip(*batches, strict=True))
                rng.shuffle(examples)
                for batch in batched(examples, BATCH, strict=True):
                    schedule.append((family, list(zip(*batch, strict=True))))
            for source, count in zip(sources, (12, 6, 6), strict=True):
                for _ in range(count):
                    kind, rows = next(source)
                    schedule.append(('review_' + kind, [rows] * len(arms)))
            rng.shuffle(schedule)
            for family, batches in schedule:
                for arm, rows in zip(arms, batches, strict=True):
                    arm.add(family, rows, shared=family.startswith('review_'))
        if arms[0].targets.digest() != arms[1].targets.digest():
            raise ValueError('The two language arms do not have identical target tokens')
        for plan in arms:
            plan.finish()
    print('FORMATS', [len(seen) for seen in labels], 'distinct prompts;', formats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('prepare')
    actions.add_parser('score').add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.lab)
    else:
        rows = list(diagnostic())
        for checkpoint in args.checkpoints:
            _score(args.lab, checkpoint, 'focus-cues', rows)
