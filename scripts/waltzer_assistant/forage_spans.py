"""Teach the final answer to a real Forage question, not the teacher's preceding replies.

After forage_chat.py: uv run --locked python scripts/waltzer_assistant/forage_spans.py \
    "$root" "$work" recall --passes 2
"""

import argparse
import csv
import json
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from random import Random

from cf_plan import completion, lesson, prefix
from forage_chat import TRAIN
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer
from overnight_pack import LAB, held_out, normalized
from tool_calling.prepare_data import _sha256


def _lessons(directory, tokenizer, reserved):
    """Resolve zero-based Unicode spans against the pinned user text, never an assistant guess."""
    source = directory / 'data/memory/train.jsonl'
    if _sha256(source) != TRAIN:
        raise ValueError('Forage answer offsets require the pinned memory training split')
    with source.open('rb') as stream:
        questions = {r['id']: [t['user'] for t in json.loads(r['scenario'])['turns']] for r in map(json.loads, stream)}
    with (directory / 'teacher/dialogues.jsonl').open('rb') as stream:
        histories = {r['id']: r['messages'] for r in map(json.loads, stream)}

    with Path(__file__).with_suffix('.tsv').open(newline='') as stream:
        for label in csv.DictReader(stream, delimiter='\t'):
            key = label['scenario']
            turn, earlier, start, end = (int(label[k]) for k in ('question', 'source', 'start', 'end'))
            users = questions[key][:turn + 1]
            if key not in histories:
                raise ValueError(f'No complete teacher history for {key}')
            messages = histories[key][:2 * turn + 1]
            if [m['content'] for m in messages if m['role'] == 'user'] != users:
                raise ValueError(f'Teacher and source disagree for {key}')
            if any(normalized(q) in reserved for q in users):
                raise ValueError(f'Reserved request in {key}')
            if not (0 <= earlier < turn and 0 <= start < end <= len(users[earlier])):
                raise ValueError(f'Invalid earlier answer span in {key}')

            # Only the answer and its stop receive loss. No metadata or future messages enter the prompt.
            prompt = prefix(tokenizer, {'tools': [], 'messages': messages})
            answer = completion(tokenizer, {'role': 'assistant', 'content': users[earlier][start:end]})
            yield lesson(prompt, answer)


def prepare(root, work, name, passes):
    """Freeze complete shuffled passes, grouping similar lengths locally to reduce padding."""
    lab = root / LAB
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    reserved, _ = held_out(root, work)
    rows = list(_lessons(work / 'forage', tokenizer, reserved))
    if passes < 1 or not rows or len(rows) % BATCH:
        raise ValueError('Expected positive passes over complete batches of Forage annotations')
    rng = Random(291228)
    with ExitStack() as stack:
        plan = Plan(lab, name, stack)
        for _ in range(passes):
            order = list(range(len(rows)))
            rng.shuffle(order)
            for group in batched(order, 5 * BATCH):
                ordered = sorted(group, key=lambda i: len(rows[i]['tokens']))
                batches = list(batched(ordered, BATCH))
                rng.shuffle(batches)
                for batch in batches:
                    plan.add('forage-answer', [rows[i] for i in batch])
        plan.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('name')
    parser.add_argument('--passes', type=int, required=True)
    args = parser.parse_args()
    prepare(args.root, args.work, args.name, args.passes)
