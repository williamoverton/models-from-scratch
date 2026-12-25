"""Does first seeing only supporting facts help when the distractors return?

uv run --locked python scripts/waltzer_assistant/support_lessons.py "$lab"
Uses the CC BY 3.0 Facebook bAbI v1.2 English 10k training files, no test data.
"""

import argparse
import tarfile
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from pathlib import Path
from random import Random

from foundation_data import turns
from lesson_plan import BATCH, Plan, encode
from model_tokenizer import Tokenizer
from priority_plan import _replay
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_row

_TASKS = (1, 2, 5, 6, 9, 10, 11, 14, 15, 18)
_DIGEST = '84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c'


def _stories(stream):
    """Preserve original event IDs, dropping earlier Q&A turns so no answer is supplied."""
    facts, examples = {}, []
    for line in stream:
        number, rest = line.decode().strip().split(' ', 1)
        if number == '1' and facts:
            yield facts, examples
            facts, examples = {}, []
        if '\t' in rest:
            question, answer, support = rest.split('\t')
            examples.append((int(number), question.strip(), answer.strip(), set(map(int, support.split()))))
        else:
            facts[int(number)] = rest.strip()
    if facts:
        yield facts, examples


def pools(lab):
    """Reserve whole stories by fingerprint; no identical displayed paragraph enters both splits."""
    archive = lab / 'external/babi/keras-v1-2.tar.gz'
    if _sha256(archive) != _DIGEST:
        raise ValueError('Wrong bAbI distribution')
    train, dev = ({k: [] for k in _TASKS} for _ in range(2))
    seen, held = set(), set()
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if not member.name.startswith('tasks_1-20_v1-2/en-10k/qa') or not member.name.endswith('_train.txt'):
                continue
            task = int(member.name.rsplit('/qa', 1)[1].split('_')[0])
            if task not in train:
                continue
            for facts, examples in _stories(tar.extractfile(member)):
                reserve = sha256(' '.join(facts.values()).encode()).digest()[0] < 40
                for end, question, answer, support in examples:
                    before = [i for i in facts if i < end]
                    if len(before) > 16 or len(before) <= len(support) or not support.issubset(before):
                        continue
                    paragraph = ' '.join(facts[i] for i in before)
                    relevant = ' '.join(facts[i] for i in before if i in support)
                    if (paragraph, question) in seen:
                        continue
                    seen.add((paragraph, question))
                    if reserve:
                        # Single facts recur across many stories. Hold out the full evaluation context.
                        held.add(paragraph)
                    (dev if reserve else train)[task].append((paragraph, relevant, question, answer))
    for task in _TASKS:
        train[task] = [row for row in train[task] if row[0] not in held and row[1] not in held]
        Random(491 + task).shuffle(train[task])
        Random(703 + task).shuffle(dev[task])
    return train, dev


def exercise(task, row, *, short):
    """Present the same question with all preceding events or only its annotated support."""
    full, relevant, question, answer = row
    if task in (6, 9, 10, 18):
        instruction = 'Reply YES, NO or MAYBE.' if task == 10 else 'Reply YES or NO only.'
        answer = answer.upper()
    else:
        instruction = 'Give only the answer.'
        answer = ' ' + answer
    text = f'{relevant if short else full}\n{question} {instruction}'
    return turns('babi', [(text, answer)])


def prepare(lab):
    """Match the question order, targets and replays across branches. Only early distractors differ."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    bank, dev = pools(lab)
    print('bAbI available', {k: (len(bank[k]), len(dev[k])) for k in _TASKS}, flush=True)
    rows = {k: iter(v) for k, v in bank.items()}
    replay = {
        'action': islice(_replay(lab, 'varied-words', {'menu', 'fields', 'v3'}), 1000, None),
        'control': _replay(lab, 'uniform-words', {'public', 'removal', 'literal', 'composed', 'new_fields'}),
        'read': _replay(lab, 'ordinary-words', {'common', 'story', 'chat', 'ground', 'dialogue', 'bool'}),
        'reason': _replay(lab, 'assisted-words', {'calculator', 'digits', 'quartz', 'ropes', 'logic', 'sentiment'}),
    }
    rng, stats = Random(1778), Counter()
    with ExitStack() as stack:
        whole = Plan(lab, 'fullstory-words', stack)
        scaffold = Plan(lab, 'support-words', stack)
        for block in range(120):
            schedule = ['action'] * 26 + ['control'] * 16 + ['read'] * 16 + ['reason'] * 12 + list(_TASKS) * 3
            rng.shuffle(schedule)
            for task in schedule:
                if task in replay:
                    family, batch = next(replay[task])
                    whole.add(family, batch)
                    scaffold.add(family, batch)
                    continue
                family = f'babi{task}'
                examples = [next(rows[task]) for _ in range(BATCH)]
                for plan in (whole, scaffold):
                    short = block < 60 and plan is scaffold
                    batch = [spaced_row(tokenizer, family, encode(tokenizer, exercise(task, row, short=short)), stats)
                             for row in examples]
                    plan.add(family, batch, shared=block >= 60)
        if whole.targets.digest() != scaffold.targets.digest():
            raise ValueError('Curricula disagree on answers')
        whole.finish()
        scaffold.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
