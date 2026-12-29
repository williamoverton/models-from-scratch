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


def _lessons(directory, tokenizer, reserved, source_spacing, evidence_only):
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

            # No annotation metadata or future messages enter the prompt.
            prompt = prefix(tokenizer, {'tools': [], 'messages': messages})
            statement = users[earlier]
            text = statement[start:end]
            # User turns start with a space in Waltzer. A leading space can change the entire first token.
            spaced = source_spacing and (start == 0 or statement[start - 1] == ' ')
            answer = completion(tokenizer, {'role': 'assistant', 'content': ' ' + text if spaced else text})

            # Sort on the unmodified length so the comparison uses identical batches.
            pieces = len(tokenizer.encode(text)) if spaced else len(answer) - 1
            row = lesson(prompt, answer)
            if evidence_only:
                # The phrase is evidence for an answer, not necessarily the end of one.
                row['loss_mask'][-1] = False
            yield len(prompt) + pieces, row


def prepare(root, work, name, passes, *, source_spacing, evidence_only):
    """Freeze complete shuffled passes, grouping similar lengths locally to reduce padding."""
    lab = root / LAB
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    reserved, _ = held_out(root, work)
    rows = list(_lessons(work / 'forage', tokenizer, reserved, source_spacing, evidence_only))
    if passes < 1 or not rows or len(rows) % BATCH:
        raise ValueError('Expected positive passes over complete batches of Forage annotations')
    rng = Random(291228)
    with ExitStack() as stack:
        plan = Plan(lab, name, stack)
        for _ in range(passes):
            order = list(range(len(rows)))
            rng.shuffle(order)
            for group in batched(order, 5 * BATCH):
                ordered = sorted(group, key=lambda i: rows[i][0])
                batches = list(batched(ordered, BATCH))
                rng.shuffle(batches)
                for batch in batches:
                    plan.add('forage-answer', [rows[i][1] for i in batch])
        plan.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('name')
    parser.add_argument('--passes', type=int, required=True)
    parser.add_argument('--source-spacing', action='store_true',
                        help='Keep the preceding space when copying a phrase from an earlier user message')
    parser.add_argument('--evidence-only', action='store_true',
                        help='Teach the phrase without rewarding an immediate stop')
    args = parser.parse_args()
    prepare(args.root, args.work, args.name, args.passes,
            source_spacing=args.source_spacing, evidence_only=args.evidence_only)
