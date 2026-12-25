"""Human evidence contrasts for the assistant curriculum, never a source of tool calls."""

import csv
import json
from collections import defaultdict
from itertools import batched
from random import Random

from foundation_data import _rows, turns

_LABELS = ('entailment', 'neutral', 'contradiction')


def _cad(lab, name):
    """Read Kaushik et al.'s original and human-edited documents together."""
    with (lab / 'external/counterfactual' / name).open() as f:
        yield from csv.DictReader(f, delimiter='\t')


def _review_pairs(lab, training):
    """Never split a counterfactual pair or recycle a development review in training."""
    excluded = {r['Text'] for r in _cad(lab, 'dev_paired.tsv')} if training else set()
    path = 'train_paired.tsv' if training else 'dev_paired.tsv'
    for a, b in batched(_cad(lab, path), 2, strict=True):
        if a['batch_id'] != b['batch_id'] or {a['Sentiment'], b['Sentiment']} != {'Positive', 'Negative'}:
            raise ValueError('Incomplete counterfactual sentiment pair')
        if a['Text'] not in excluded and b['Text'] not in excluded and max(len(a['Text']), len(b['Text'])) <= 1250:
            yield a, b


def reviews(lab, *, training):
    """A label flip should follow the edited review, not YES/NO option order."""
    rng = Random(314)
    pairs = list(_review_pairs(lab, training))
    while True:
        rng.shuffle(pairs)
        for pair in pairs:
            question = rng.choice(('Did they enjoy the movie?', 'Was the reviewer positive?',
                                   'Did this person like the film?')) if training else 'Did the writer like this movie?'
            instruction = rng.choice(('Say YES or NO only.', 'Answer NO or YES.', 'Reply YES or NO.'))
            for row in pair:
                prompt = f"Review: {row['Text'].strip()}\n{question} {instruction}"
                answer = 'YES' if row['Sentiment'] == 'Positive' else 'NO'
                case = turns('sentiment', [(prompt, answer)])
                case['execution']['pair_id'] = row['batch_id']
                yield case
        if not training:
            return


def _entailment_groups(lab, training):
    """Contrast changed premises (CAD) with changed claims (SNLI), keeping all three labels."""
    development = list(_cad(lab, 'dev.tsv'))
    excluded = {r[key] for r in development for key in ('sentence1', 'sentence2')} if training else set()
    by_claim = defaultdict(dict)
    for r in _cad(lab, 'train.tsv') if training else development:
        if r['sentence1'] not in excluded and r['sentence2'] not in excluded:
            by_claim[r['sentence2']][r['gold_label']] = (r['sentence1'], r['sentence2'])
    edited = [group for group in by_claim.values() if len(group) == 3]
    if not training:
        yield from edited
        return
    rng = Random(408)
    by_premise = defaultdict(dict)
    for r in _rows(lab / 'external', 'snli', 'train'):
        p, h = r['premise'], r['hypothesis']
        if p in excluded or h in excluded or r['label'] < 0 or len(p) > 185 or len(h) > 125:
            continue
        by_premise[p][_LABELS[r['label']]] = (p, h)
    original = [group for group in by_premise.values() if len(group) == 3]
    rng.shuffle(original)
    rng.shuffle(edited)
    for i, group in enumerate(original):
        if i % 2 == 0:
            yield edited[(i // 2) % len(edited)]
        yield group


def entailment(lab, *, training):
    """Explicitly distinguish a contradicted claim from one with insufficient evidence."""
    rng = Random(88)
    for i, group in enumerate(_entailment_groups(lab, training)):
        labels = ('true', 'unknown', 'false')
        if training:
            labels = rng.choice((labels, ('TRUE', 'UNKNOWN', 'FALSE'), ('YES', 'UNKNOWN', 'NO')))
        options = list(labels)
        if training:
            rng.shuffle(options)
        choices = f'{options[0]}, {options[1]} or {options[2]}'
        for key, target in zip(_LABELS, labels, strict=True):
            fact, claim = group[key]
            prompt = f'{fact}\nClaim: {claim}\nBased only on the text, reply {choices}.'
            case = turns('entailment', [(prompt, target)])
            case['execution']['triple_id'] = i
            yield case


def reading(lab):
    """Ask two answerable questions and one unanswerable question of the same paragraph."""
    rng = Random(888)
    used = set()
    for name in ('span', 'missing'):
        with (lab / f'pool/train-{name}.jsonl').open() as stream:
            used.update(c['execution']['source_id'] for c in map(json.loads, stream))
    passages = defaultdict(lambda: ({}, []))
    for row in _rows(lab / 'sources', 'squad_v2', 'train'):
        context, question = row['context'], row['question']
        if row['id'] in used or len(context) > 1080 or len(question) > 160:
            continue
        spans, missing = passages[context]
        answers = row['answers']['text']
        if not answers:
            missing.append(question)
        elif len(answers[0]) <= 54 and answers[0] in context:
            spans[answers[0]] = question
    groups = [text for text, (spans, missing) in passages.items() if len(spans) >= 2 and missing]
    rng.shuffle(groups)
    for text in groups:
        spans, missing = passages[text]
        selected = [(spans[a], a) for a in rng.sample(list(spans), 2)] + [(rng.choice(missing), 'UNKNOWN')]
        rng.shuffle(selected)
        for question, answer in selected:
            prompt = f'{text}\n{question}\nGive just the answer from the passage, or UNKNOWN if it is missing.'
            yield turns('ground', [(prompt, answer)])
