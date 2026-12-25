"""Freeze equal counterfactual and replay lessons for direct and planning assistants.

uv run --locked python scripts/waltzer_assistant/cf_plan.py "$lab" "$old/combined-words.jsonl"
Add --broad to include everyday services, signature changes and factual comparisons.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from random import Random

import cf_evidence
import cf_logic
import cf_semantics
import cf_services
import cf_tools
import conversation_lessons
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer
from reply import Turn
from tool_calling.framing import format_prefix, format_record
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_case

FAMILIES = {'tools': cf_tools.group, 'evidence': cf_evidence.group, 'logic': cf_logic.group}
DEV_GROUPS = 96


def prefix(tokenizer, case):
    """Expose only the menu and submitted history, never the task, operation or target."""
    return format_prefix(tokenizer, spaced_case({'tools': case['tools'], 'messages': case['messages']}))


def completion(tokenizer, target):
    """Supervise the final action including its real stop, not an EOD after EXECUTE."""
    final = format_record(tokenizer, spaced_case({'tools': [], 'messages': [target]}))['tokens']
    return final[1:-1] if 'tool_call' in target else final[1:]


def lesson(prompt, output):
    """Mask the entire prompt including any earlier assistant answers and tool results."""
    return {'tokens': prompt + output, 'loss_mask': [False] * len(prompt) + [True] * len(output)}


def operation(tokenizer, case):
    """Render the verifiable operation using controls unavailable to user text."""
    ids = tokenizer.control_token_ids
    return [ids['<THINK>'], *tokenizer.encode(case['plan']), ids['<END_THINK>']]


def _checked(tokenizer, case, output):
    """Require the runtime to recover exactly the same target from each training variant."""
    turn = Turn(tokenizer, case['tools'], spaced=True)
    for token in output:
        if turn.response is not None:
            raise ValueError('Tokens after a stop')
        turn.accept(token)
    if turn.response != case['target']:
        raise ValueError(f'Invalid completion for {case["task"]}')


def _key(prompt):
    """Match complete serialized histories, irrespective of answer labels."""
    return sha256(json.dumps(prompt).encode()).digest()


def _conversation(index):
    """Convert previous everyday episodes to first decisions or a resolved follow-up."""
    common, _, brief = conversation_lessons.group(index)
    for case in [*common, brief]:
        messages = case['messages']
        boundary = 3 if case is brief else 1
        target = messages[boundary]
        if 'tool_call' in target:
            tool = next(t for t in case['tools'] if t['name'] == target['tool_call']['name'])
            label = tool['description'].removeprefix('Look up the ').split(' by ')[0]
            plan = f'lookup {label}'
        elif target['content'].endswith('?'):
            plan = 'ask missing field'
        else:
            plan = 'read supplied detail'
        yield {'task': 'conversation', 'tools': case['tools'], 'messages': messages[:boundary],
               'target': target, 'plan': plan}


def _development(tokenizer, families):
    """Reject overlap with generated development prompts before writing a training plan."""
    return {_key(prefix(tokenizer, case)) for group in families.values()
            for i in range(DEV_GROUPS) for case in group('dev', i)}


def _check_replay(tokenizer, batch, held_out, old_size):
    """The old tokenizer is a prefix of the fork; don't reinterpret its assistant masks."""
    assistant = tokenizer.control_token_ids['<ASSISTANT>']
    for row in batch:
        tokens = row['tokens']
        if max(tokens) >= old_size:
            raise ValueError('Invalid ID in replay')
        for i, token in enumerate(tokens):
            if token == assistant and _key(tokens[:i + 1]) in held_out:
                raise ValueError('Development prompt in replay')


def prepare(lab, source, steps, *, broad=False):
    """Pair rows by construction; one batch holds all six changes to the same scene."""
    if steps < 10 or steps % 10:
        raise ValueError('Use complete ten-update blocks')
    origin = json.loads((lab / 'origin.json').read_bytes())
    identity = origin['identity']
    tokens = lab / 'base/tokenizer.json'
    if _sha256(source) != identity['plan'] or _sha256(tokens) != origin['new']['tokenizer']:
        raise ValueError('Expected the frozen parent plan and expanded tokenizer')
    tokenizer = Tokenizer.load(tokens)
    families = dict(FAMILIES)
    if broad:
        families.update(services=cf_services.group, semantics=cf_semantics.group)
    dev = _development(tokenizer, families)
    rng = Random(42)
    unique = set()
    counts = Counter()
    with ExitStack() as stack, source.open() as replay:
        root = 'broad-' if broad else ''
        direct, think = (Plan(lab, root + arm, stack) for arm in ('direct', 'think'))
        focus = Plan(lab, root + 'focus', stack) if broad else None
        arms = (direct, think, focus) if focus else (direct, think)
        for _ in range(steps // 10):
            block = ['replay'] * 3
            if broad:
                block += ['tools', 'evidence', 'logic', 'services', 'services', 'semantics', 'conversation']
            else:
                block += ['tools'] * 3 + ['evidence'] * 2 + ['logic'] * 2
            rng.shuffle(block)
            for family in block:
                index = counts[family]
                counts[family] += 1
                if family == 'replay':
                    name, batch = json.loads(next(replay))
                    _check_replay(tokenizer, batch, dev, origin['vocab_size'])
                    for plan in arms:
                        plan.add('prior_' + name, batch)
                    continue
                ordinary, planned, selective = [], [], []
                cases = (_conversation(index + 60000) if family == 'conversation'
                         else families[family]('train', index))
                for case in cases:
                    prompt = prefix(tokenizer, case)
                    key = _key(prompt)
                    if key in dev:
                        raise ValueError('Development prompt in training')
                    unique.add(key)
                    final = completion(tokenizer, case['target'])
                    extended = operation(tokenizer, case) + final
                    _checked(tokenizer, case, final)
                    _checked(tokenizer, case, extended)
                    ordinary.append(lesson(prompt, final))
                    planned.append(lesson(prompt, extended))
                    if focus:
                        # Spend the extra steps on reading and reasoning. Don't cue the action
                        # by attaching a plan only to refusals, clarifications or correct calls.
                        plan_here = (family in ('logic', 'evidence', 'semantics')
                                     or case['messages'][-1]['role'] == 'tool')
                        selective.append(planned[-1] if plan_here else ordinary[-1])
                if len(ordinary) != BATCH:
                    raise ValueError('Incomplete counterfactual batch')
                direct.add(family, ordinary, shared=False)
                think.add(family, planned, shared=False)
                if focus:
                    focus.add(family, selective, shared=False)
        for plan in arms:
            plan.finish()
    print('PAIRED', dict(counts), 'distinct training prompts', len(unique), 'development', len(dev))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('replay', type=Path)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--broad', action='store_true', help='Prepare direct, full and focused planning copies')
    args = parser.parse_args()
    prepare(args.lab, args.replay, args.steps, broad=args.broad)
