"""Matched binary lessons and fixed probes for exact answer formats."""

from collections import defaultdict
from random import Random

from simple_cases import cases


_UPPER = ('YES', 'NO')
_LOWER = ('yes', 'no')
_DIGITS = ('1', '0')
_LETTERS = ('A', 'B')
_REPLY = 'Reply with {} or {}.'
_ONLY = 'Answer with either "{}"/"{}" only.'
_MAPPING = 'Answer with {} or {}. Nothing else.'


def _binary(kind, turns):
    """Select only single questions with a definite yes/no answer."""
    return kind in ('direct', 'review') and len(turns) == 1 and turns[0][1] in ('Yes.', 'No.')


def _prompt(question, instruction, before):
    """Vary placement without changing the question or its punctuation."""
    return f'{instruction} {question}' if before else f'{question} {instruction}'


def _formats():
    """Cross wording, display order and placement independently of the correct label."""
    words = (_REPLY, 'Write only {} or {}.', 'Choose "{}" or "{}".', 'Respond with {} or {} only.')
    numbers = (_REPLY, 'Write only {} or {}.')
    for before in (False, True):
        for reverse in (False, True):
            for labels in (_UPPER, _LOWER):
                options = labels[::-1] if reverse else labels
                for template in words:
                    yield labels, template.format(*options), before
            for labels in (_DIGITS, _DIGITS[::-1]):
                options = (f'{labels[0]} for yes', f'{labels[1]} for no')
                if reverse:
                    options = options[::-1]
                for template in numbers:
                    yield labels, template.format(*options), before


def instruction_batches(batches, seed):
    """Replace three quarters of each kind/answer stratum without moving lessons."""
    result = [batch.copy() for batch in batches]
    strata = defaultdict(list)
    for batch in result:
        for index, (kind, turns) in enumerate(batch):
            if _binary(kind, turns):
                question, answer = turns[0]
                strata[kind, answer].append((batch, index, question))

    rng = Random(seed)
    formats = list(_formats())
    for (_, answer), slots in strata.items():
        rng.shuffle(slots)
        for i in range(3 * len(slots) // 4):
            batch, index, question = slots[i]
            (yes, no), instruction, before = formats[i % len(formats)]
            prompt = _prompt(question, instruction, before)
            batch[index] = ('contract', [[prompt, yes if answer == 'Yes.' else no]])
    return result


def _case(case, variant, labels, instruction):
    """Keep the labels in semantic order even when listing the negative one first."""
    question, answer = case['turns'][0]
    return dict(kind=case['kind'], pair=case['pair'], variant=variant, question=question,
                prompt=_prompt(question, instruction, variant == 'before'),
                positive=answer == 'Yes.', labels=list(labels))


def amazon_case(case):
    """Apply only the app's exact instruction to a single review."""
    return _case(case, 'upper', _UPPER, _ONLY.format(*_UPPER))


def instruction_cases(split):
    """Keep the question fixed while changing one answer requirement at a time."""
    for case in cases(split):
        if not _binary(case['kind'], case['turns']):
            continue
        yield _case(case, 'seen', _UPPER, _REPLY.format(*_UPPER))
        yield _case(case, 'upper', _UPPER, _ONLY.format(*_UPPER))
        yield _case(case, 'order', _UPPER, _ONLY.format(*reversed(_UPPER)))
        yield _case(case, 'lower', _LOWER, _ONLY.format(*_LOWER))
        yield _case(case, 'before', _UPPER, _ONLY.format(*_UPPER))
        for variant, labels in (('digits', _DIGITS), ('letters', _LETTERS)):
            yes, no = labels
            positive, negative = f'"{yes}" for yes', f'"{no}" for no'
            yield _case(case, variant, labels, _MAPPING.format(positive, negative))
            yield _case(case, variant + '_order', labels, _MAPPING.format(negative, positive))
            swapped = _MAPPING.format(f'"{no}" for yes', f'"{yes}" for no')
            yield _case(case, variant + '_flip', labels[::-1], swapped)
