"""Teach short natural replies as well as selecting or quoting a particular option."""

import csv
import re
from pathlib import Path
from random import Random

from foundation_data import _rows, turns
from qualitative_pairs import _UNSAFE
from tool_calling.prepare_data import _sha256

_SOURCES = {
    'cosmosqa/train.csv': 'd8d5ca1f9f6534b6530550718591af89372d976a8fc419360fab4158dee4d0b2',
    'cosmosqa/valid.csv': 'a6a94fc1463ca82bb10f98ef68ed535405e6f5c36e044ff8e136b5c19dea63f3',
    'commonsense_qa/data/train-00000-of-00001.parquet': 'b0449767ed986bfc2ca52b1244a46ef12f732756727f3cb0a4ab69ac8b3d282b',
    'commonsense_qa/data/validation-00000-of-00001.parquet': 'bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660',
}
# Use short everyday wording; exclude personal identifiers, hazardous or adult subjects and non-answers.
_SKIP = re.compile(r'\d{5}|[<>@]|https?:|\bwww\.|\b(?:kill\w*|blood|sex\w*|assault\w*|drugs?|porn\w*|'
                   r'cancer\w*|pregnan\w*|rape\w*|rapist|drunk|naked|racis\w*|disorder|bacteria\w*|pills?|'
                   r'medical|vaccine\w*|gun\w*|shot|stabb\w*|virus\w*|murder\w*|alcohol|suicid\w*|'
                   r'fuck\w*|shit\w*|bitch\w*|damn\w*|sucks?|died|die|dead|death|abuse\w*|'
                   r'stupid|hate|idiot|divorc\w*|injur\w*|disease\w*|diagnos\w*|crim\w*|robbery|'
                   r'religio\w*|god|christ\w*|politic\w*|president|muslim\w*|jewish|ethnic\w*|'
                   r'bank|emails?|addresses|phone|social security|personal information|credit card)\b', re.IGNORECASE)
_NONE = re.compile(r'\b(?:none|all|both|neither) of (?:the |these )?(?:above|other|those|these|choices|options)',
                   re.IGNORECASE)


def _clean(s):
    """Undo split punctuation in the narrative CSV without changing substantive words."""
    text = re.sub(r'\s+([,.?!:;])', r'\1', ' '.join(s.strip().split()))
    return re.sub(r"\s+('(?:s|d|ll|m|re|ve)|n't)\b", r'\1', text)


def _stories(root: Path, split):
    """Stream only the original authors' local CSV, never upstream code."""
    with (root / f'cosmosqa/{split}.csv').open(newline='') as f:
        yield from csv.DictReader(f)


def _sources(root):
    """Separate held passages before turning multiple-choice questions into ordinary language."""
    for name, digest in _SOURCES.items():
        if _sha256(root / name) != digest:
            raise ValueError(f'Unexpected question source: {name}')
    held = {_clean(r['context']).casefold() for r in _stories(root, 'valid')}
    for row in _stories(root, 'train'):
        context = _clean(row['context'])
        if context.casefold() in held or not 50 <= len(context) <= 580:
            continue
        answers = [_clean(row[f'answer{i}']) for i in range(4)]
        yield 'story', context, _clean(row['question']), answers, int(row['label'])
    held = {_clean(r['question']).casefold() for r in _rows(root, 'commonsense_qa', 'validation')}
    for row in _rows(root, 'commonsense_qa', 'train'):
        question = _clean(row['question'])
        if question.casefold() in held:
            continue
        choices = row['choices']
        yield 'common', '', question, [_clean(a) for a in choices['text']], choices['label'].index(row['answerKey'])


def pool(root):
    """Strip 'none of the above' distractors, drop uncertain targets and duplicate options."""
    eligible = {'story': [], 'common': []}
    seen = set()
    for kind, context, question, options, correct in _sources(root):
        prompt = (context + '\n' + question).strip()
        target = options[correct]
        if not 9 <= len(question) <= 192 or not question.endswith('?') or prompt.casefold() in seen:
            continue
        if _NONE.search(target) or 'following' in question.casefold() or 'above choices' in question.casefold():
            continue
        choices = [x for x in options if not _NONE.search(x)]
        if len(choices) < 3 or len({x.casefold().rstrip('.!?') for x in choices}) != len(choices):
            continue
        if any(not 1 <= len(x) <= 94 for x in choices):
            continue
        text = ' '.join((prompt, *choices))
        if _UNSAFE.search(text) or _SKIP.search(text):
            continue
        seen.add(prompt.casefold())
        eligible[kind].append((prompt, choices, target))
    return eligible


def presentations(rows, seed):
    """Give the same question in two different formats and never fix its answer position."""
    rng = Random(seed)
    examples = list(rows)
    letters = ('Reply with one letter.', 'Give only the letter of your answer.', 'Answer with the letter only.')
    words = ('Copy the best option, without its letter.', 'Answer with the text of one choice only.')
    while True:
        rng.shuffle(examples)
        for prompt, options, correct in examples:
            alternatives = [x for x in options if x != correct]
            selected = rng.sample(alternatives, rng.randint(1, min(3, len(alternatives))))
            selected.append(correct)
            rng.shuffle(selected)
            labels = 'ABCD'[:len(selected)]
            order = '\n'.join(f'{label}. {value}' for label, value in zip(labels, selected, strict=True))
            first = f'{prompt}\n{order}\n{rng.choice(letters)}'
            letter = labels[selected.index(correct)]
            yield turns('letter', [(first, letter)])
            # Stories have usable short human answers; do not teach an arbitrary choice as the only fact.
            open_question = not re.search(r'\b(which|choice|option)\b', prompt.rpartition('\n')[2], re.IGNORECASE)
            if '\n' in prompt and rng.randrange(2) and open_question:
                yield turns('brief', [(prompt, correct)])
            else:
                second = f'{prompt}\n{order}\n{rng.choice(words)}'
                yield turns('phrase', [(second, ' ' + correct)])
