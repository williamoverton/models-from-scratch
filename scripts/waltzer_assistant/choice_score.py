"""Score everyday causes and consequences, with order and answer-format controls.

uv run --locked python scripts/waltzer_assistant/choice_score.py "$checkpoint"
Use --final only once after model selection for COPA's original test partition.
"""

import argparse
import json
import tarfile
from collections import Counter
from itertools import batched
from pathlib import Path
from xml.etree import ElementTree

import torch
from foundation_data import _rows
from score_assistant import load
from shared.precision import autocast
from tool_calling.framing import format_prefix
from tool_calling.prepare_data import _sha256
from torch.nn.utils.rnn import pad_sequence
from word_boundaries import spaced_case

_COPA = '5145348834d2081ad90da0397d1db3d70fa044e506bd8ce224194d24b04cdbbe'
_BOOK = '92e5e68e4da7bec7d130d925385abf377c2d82b89a16de502b4e1b9cf3f50a26'


def causal(root, final):
    """Read only the selected XML questions, never run anything from the distribution."""
    path = root / 'copa/COPA-resources.tgz'
    if _sha256(path) != _COPA:
        raise ValueError('Unexpected COPA archive')
    split = 'test' if final else 'dev'
    with tarfile.open(path) as archive:
        data = archive.extractfile(f'COPA-resources/datasets/copa-{split}.xml').read()
    for item in ElementTree.fromstring(data):
        kind = item.get('asks-for')
        stem = 'What most likely caused this?' if kind == 'cause' else 'What most likely happened as a result?'
        yield (item.get('id'), f"{item.findtext('p')} {stem}", [item.findtext('a1'), item.findtext('a2')],
               int(item.get('most-plausible-alternative')) - 1, kind)


def science(root, with_fact):
    """Keep the question and all four options fixed while adding the associated fact."""
    if _sha256(root / 'openbookqa/additional/validation-00000-of-00001.parquet') != _BOOK:
        raise ValueError('Unexpected OpenBookQA validation data')
    for row in _rows(root, 'openbookqa', 'validation'):
        choices = row['choices']
        supplied = f"Fact: {row['fact1']}\n" if with_fact else ''
        yield (row['id'], supplied + row['question_stem'], choices['text'],
               choices['label'].index(row['answerKey']), 'science')


def _choices(model, tokenizer, examples):
    """Measure actual letter-plus-stop and first-token ranking. Neither gets feedback or retries."""
    items = list(examples)
    labels = 'ABCD'[:len(items[0][2])]
    tokens = []
    for label in labels:
        token, = tokenizer.encode(label)
        tokens.append(token)
    label_ids = torch.tensor(tokens, device='cuda')
    ids = tokenizer.control_token_ids
    prompts = []
    for _, question, choices, _, _ in items:
        for order in (choices, choices[::-1]):
            options = '\n'.join(f'{key}. {value}' for key, value in zip(labels, order, strict=True))
            prompt = f'{question}\n{options}\nAnswer with the letter only.'
            case = spaced_case({'tools': [], 'messages': [{'role': 'user', 'content': prompt}]})
            prompts.append(torch.tensor(format_prefix(tokenizer, case)))
    guesses = [None] * len(prompts)
    for batch in batched(sorted(range(len(prompts)), key=lambda i: len(prompts[i])), 32):
        seq = [prompts[i] for i in batch]
        inputs = pad_sequence(seq, batch_first=True).to('cuda')
        rows = torch.arange(len(batch), device='cuda')
        pos = torch.tensor([len(q) - 1 for q in seq], device='cuda')
        scores = model.scores(inputs, model.hidden(inputs), (rows, pos))
        chosen = scores.argmax(-1)
        rank = scores.index_select(1, label_ids).argmax(-1)
        inputs = torch.nn.functional.pad(inputs, (0, 1))
        inputs[rows, pos + 1] = chosen
        last = model.scores(inputs, model.hidden(inputs), (rows, pos + 1))
        if not (torch.isfinite(scores).all() & torch.isfinite(last).all()).item():
            raise FloatingPointError('Nonfinite label scores')
        # A response is valid only if the free first token is the letter and the next token is EOD.
        valid = (chosen == label_ids[rank]) & (last.argmax(-1) == ids['<END_OF_DOCUMENT>'])
        for i, k, clean in zip(batch, rank.tolist(), valid.tolist(), strict=True):
            guesses[i] = (k, clean)
    for (uid, _, _, target, kind), (first, second) in zip(items, batched(guesses, 2, strict=True), strict=True):
        a, b = first[0] == target, second[0] == len(labels) - target - 1
        yield {'id': uid, 'kind': kind, 'valid': first[1], 'correct': a and first[1],
               'both': a and first[1] and b and second[1], 'rank': a, 'rank_reverse': b, 'rank_both': a and b,
               'same_letter': first[0] == second[0], 'first': first[0], 'reversed': second[0]}


@torch.inference_mode()
def run(checkpoint, final):
    """Keep the causal test set for once-only confirmation. Science is always a development control."""
    name = 'choice-final' if final else 'choice'
    path = checkpoint.with_name(f'{name}-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    lab = checkpoint.parent.parent
    root = lab / 'external'
    model, tokenizer = load(lab, checkpoint)
    report = {'sha256': _sha256(checkpoint)}
    panels = {'copa': causal(root, final)}
    if not final:
        panels.update(science=science(root, False), supported=science(root, True))
    with autocast():
        for group, source in panels.items():
            rows = list(_choices(model, tokenizer, source))
            report[group] = rows
            print(group, len(rows), dict(Counter(k for r in rows for k, v in r.items() if v is True)))
    with path.open('x') as stream:
        json.dump(report, stream)
    print('CHOICES', path, _sha256(path)[:12])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    run(args.checkpoint, args.final)
