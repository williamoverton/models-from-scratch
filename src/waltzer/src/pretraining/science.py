"""Does a base model use the question to select the right passage in SciQ?"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from statistics import fmean

from model_tokenizer import Tokenizer
import pyarrow.parquet as pq
import torch

from shared.config import checkpoint_config
from shared.model import LanguageModel

from .knowledge import evaluate
from .train_tokenizer import TOKENIZER
from .config import PROBE_DATA


_SHA256 = {
    'validation': '455dd9f1d725cd3ecbce369799a2fbbdbbfecf51ab84a86d56ba3370dc847b8a',
    'test': '3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667',
}


def _mentions(text, answer):
    """Count a whole phrase, not an occurrence inside a longer word."""
    return re.search(r'(?<!\w)' + re.escape(answer.strip()) + r'(?!\w)', text, re.I) is not None


def _pairs(groups, tokenizer, limit):
    """Match rows without replacement, keeping both answers out of both questions."""
    rng = random.Random(6108)
    for length, rows in sorted(groups.items()):
        rng.shuffle(rows)
        while len(rows) > 1:
            first = rows.pop()
            for index, second in enumerate(rows):
                if any(_mentions(x['support'] + ' ' + x['question'], y['correct_answer'])
                       for x, y in ((first, second), (second, first))):
                    continue
                passages = (first['support'] + '\n\n' + second['support'],
                            second['support'] + '\n\n' + first['support'])
                if any(len(tokenizer.encode(f"{text}\nQuestion: {row['question']}\nAnswer:")) + length - 1 > limit
                       for text in passages for row in (first, second)):
                    continue
                rows.pop(index)
                yield first, second, passages
                break


def _cases(rows, tokenizer, limit):
    """Keep raw SciQ choices separate from the matched two-passage intervention."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        passage = row['support'].lstrip()
        question = row['question']
        answer = row['correct_answer']
        choices = [answer, row['distractor1'], row['distractor2'], row['distractor3']]
        if not passage or not all(c.strip() for c in choices) or len({c.strip().casefold() for c in choices}) != 4:
            continue
        # Track whether a literal text match would identify the right answer.
        present = [_mentions(passage, c) for c in choices]
        bucket = 'absent' if not present[0] else 'multiple' if any(present[1:]) else 'only'
        lengths = [len(tokenizer.encode(' ' + c)) for c in choices]
        full = f'{passage}\nQuestion: {question}\nAnswer:'
        if len(tokenizer.encode(full)) + max(lengths) - 1 > limit:
            continue
        for mode, prompt in (('full', full), ('question', f'\nQuestion: {question}\nAnswer:'),
                             ('passage', f'{passage}\nQuestion: \nAnswer:')):
            yield mode, index, bucket, [(prompt, ' ' + c) for c in choices]

        # Each passage must contribute exactly one of the two competing answers.
        if bucket == 'only' and answer.strip() == answer and len(answer) > 1 and not _mentions(question, answer):
            groups[lengths[0]].append(dict(row, index=index, support=passage))

    for first, second, (forward, backward) in _pairs(groups, tokenizer, limit):
        group = (first['index'], second['index'])
        for target, other in ((first, second), (second, first)):
            for mode, evidence in (('pair-question', ''), ('forward', forward), ('backward', backward)):
                prompt = f"{evidence}\nQuestion: {target['question']}\nAnswer:"
                choices = [(prompt, ' ' + x['correct_answer']) for x in (target, other)]
                yield mode, target['index'], group, choices


def main() -> None:
    """Score a frozen 32K base model; keep the test set for the final comparison."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    split = 'test' if args.final else 'validation'
    output = args.checkpoint.parent / f'science-{split}-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    source = PROBE_DATA / 'sciq/data' / f'{split}-00000-of-00001.parquet'
    if sha256(source.read_bytes()).hexdigest() != _SHA256[split]:
        raise ValueError(f'Wrong SciQ {split} file.')
    if meta['vocab_size'] != 32768 or sha256(TOKENIZER.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Expected the matched 32K tokenizer.')
    tokenizer = Tokenizer.load(TOKENIZER)
    config = checkpoint_config(meta['settings'])
    model = LanguageModel(meta['vocab_size'], config).cuda().eval()
    model.load_state_dict(saved['model'])

    # Group similar input lengths to avoid padding short questions to long passages.
    cases = _cases(pq.read_table(source).to_pylist(), tokenizer, config.context_length)
    results = evaluate(model, tokenizer, sorted(cases, key=lambda case: len(case[3][0][0])))
    with output.open('x') as stream:
        json.dump({'checkpoint': str(args.checkpoint), 'split': split, 'tasks': results}, stream, allow_nan=False)
    for task, records in results.items():
        print(task, len(records), f"{fmean(r['margin'] > 0 for r in records):.2%}")


if __name__ == '__main__':
    main()
