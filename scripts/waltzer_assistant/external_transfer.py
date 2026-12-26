"""Score local copies on untouched third-party questions. See EXPERIMENTS_LOG.md for source revisions.

uv run --locked python scripts/waltzer_assistant/external_transfer.py "$lab" "$lab/reason/step-16000.pt"
Add --spaced only for the matching wire format. Reserve --final for the selected assistant.
"""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
import torch
from evidence_lessons import entailment, reviews
from score_assistant import answers, call_scores
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

# Broad categories only: avoid unrelated data and don't silently substitute one
# API for another with the same purpose when constructing a missing-tool case.
_TOPICS = (
    'match team tournament league football soccer basketball baseball tennis hockey cricket player',
    'film book movie tv episode artist series song music album author concert video show',
    'city country region airport route station weather forecast temperature location coordinates distance map',
    'length area perimeter volume circle triangle number integer fibonacci sequence prime angle cube sum average rectangle',
    'word language translation dictionary translate sentence phrase text string substring palindrome letter',
    'product order price currency restaurant food recipe ticket meal train flight hotel travel shop cost store package',
    'year day date birthday calendar leap hours minute hour month week duration schedule',
)
_EXCLUDE = re.compile(r'\b(?:ip|password|secret|security|domain|login|credit|payment|delete|create|user|gambling|'
                      r'drug|disease|patient|therapy|social|private|personal|adult|account|police|medical|crypto\w*|'
                      r'crime|divorce|alimony|hash|phone|email|token|attack|bank|weapon\w*|genetic\w*)\b|://|@', re.IGNORECASE)


def _api_pool(path):
    """Keep one complete scalar call per name with all required values visible in the request."""
    if _sha256(path) != 'e6d92ab86e12ba8680b2772fb7835617722a1a6088717cf3bc6c7e0582c7db75':
        raise ValueError('Unexpected SmolTalk APIGen data')
    topics = [set(words.split()) for words in _TOPICS]
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(2048):
        for row in batch.to_pylist():
            system, user, response = (m['content'] for m in row['messages'])
            if not response.startswith('<tool_call>') or len(user) > 330:
                continue
            calls = json.loads(response.removeprefix('<tool_call>').removesuffix('</tool_call>'))
            if len(calls) != 1:
                continue
            name, args = calls[0]['name'], calls[0].get('arguments', {})
            if name in seen or not isinstance(args, dict) or not 1 <= len(args) <= 3:
                continue
            if not all(type(v) in (int, str, float) and 0 < len(str(v)) <= 52 and str(v) in user for v in args.values()):
                continue
            catalog = json.loads(system.partition('<tools>')[2].partition('</tools>')[0])
            # Both flat declarations and nested JSON Schema functions occur in this split.
            definitions = (tool.get('function', tool) for tool in catalog)
            matches = [tool for tool in definitions if tool['name'] == name]
            if len(matches) != 1:
                continue
            definition = matches[0]
            params = definition['parameters']
            if params.get('type') == 'object':
                params = params['properties']
            desc = definition['description']
            if set(params) != set(args) or len(desc) > 225 or _EXCLUDE.search(user + ' ' + desc + ' ' + name.replace('_', ' ')):
                continue
            words = set(re.findall('[a-z]+', (name + ' ' + desc).lower()))
            group = {i for i, terms in enumerate(topics) if words & terms}
            if not group:
                continue
            tool = {'name': name, 'description': desc, 'parameters': list(params)}
            call = {'name': name, 'arguments': [str(args[k]) for k in params]}
            seen.add(name)
            yield group, tool, [{'role': 'user', 'content': user}, {'role': 'assistant', 'tool_call': call}]


def menus(lab):
    """All choices are real target functions elsewhere in the panel. Vary order and availability."""
    path = lab / 'external/smoltalk/data/apigen-80k/train-00000-of-00001.parquet'
    pool = list(_api_pool(path))
    rng = Random(311)
    rng.shuffle(pool)
    for i, (group, tool, messages) in enumerate(pool):
        others = [other for tags, other, _ in pool if group.isdisjoint(tags)]
        first, second, spare = rng.sample(others, 3)
        menu = [first, second]
        menu.insert(i % 3, tool)
        yield {'tools': menu, 'messages': messages}, {'tools': [spare if t is tool else t for t in menu],
                                                     'messages': messages[:1]}


def _apis(model, tokenizer, lab, spaced):
    """The missing-tool counterpart gets no target call in its prefix. Measure abstention only."""
    positive, negative = zip(*menus(lab), strict=True)
    if spaced:
        positive = [spaced_case(x) for x in positive]
        negative = [spaced_case(x) for x in negative]
    reverse = [{**x, 'tools': x['tools'][::-1]} for x in positive]
    scored = call_scores(model, tokenizer, positive)
    reversed_scores = call_scores(model, tokenizer, reverse)
    without = answers(model, tokenizer, negative, budget=1)
    for case, row, other, no in zip(positive, scored, reversed_scores, without, strict=True):
        target = case['messages'][1]['tool_call']
        yield {**row, 'name': target['name'], 'arity': len(target['arguments']),
               'reverse': other['call_exact'], 'both': row['call_exact'] and other['call_exact'],
               'false_call': no['called'], 'both_and_decline': row['call_exact'] and other['call_exact'] and not no['called']}


def _math(model, tokenizer, lab, spaced, final):
    """Separate parsing English from solving the supplied arithmetic. Never execute dataset expressions."""
    part = 'test' if final else 'train'
    path = lab / f'external/svamp/data/{part}-00000-of-00001.parquet'
    source = pq.read_table(path).to_pylist()
    prompts = []
    for row in source:
        equation = re.sub(r'\.0\b', '', row['Equation'])
        for question in (row['Body'] + ' ' + row['Question'], 'Calculate ' + equation + '.'):
            case = {'tools': [], 'messages': [{'role': 'user', 'content': question + ' Give just the number.'}]}
            prompts.append(spaced_case(case) if spaced else case)
    outputs = answers(model, tokenizer, prompts, budget=16)
    for i, row in enumerate(source):
        story, calc = outputs[2 * i:2 * i + 2]
        target = row['Answer']
        yield {'id': row['ID'], 'type': row['Type'], 'target': target,
               'story': story['stop'] and story['text'].strip() == target,
               'calc': calc['stop'] and calc['text'].strip() == target,
               'story_output': story['text'], 'calc_output': calc['text']}


def _contrasts(model, tokenizer, source, spaced, size):
    """Require every response in the matched human edit group, not just the majority label."""
    cases = [spaced_case(case) if spaced else case for case in source]
    prompts = [{**x, 'messages': x['messages'][:1]} for x in cases]
    outputs = answers(model, tokenizer, prompts, budget=10)
    for i in range(0, len(cases), size):
        expected = [x['messages'][1]['content'] for x in cases[i:i + size]]
        responses = outputs[i:i + size]
        correct = [r['stop'] and r['text'] == y for r, y in zip(responses, expected, strict=True)]
        yield {'labels': expected, 'predicted': [r['text'] for r in responses], 'correct': sum(correct),
               'all': all(correct), 'distinct': len({r['text'] for r in responses}) == size}


@torch.inference_mode()
def score(lab, checkpoint, spaced, final):
    """Save every transfer decision. CAD has separate training and development partitions."""
    name = 'external-final' if final else 'external'
    path = checkpoint.with_name(f'{name}-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    model, tokenizer = load_assistant(lab, checkpoint)
    with autocast():
        results = {'math': list(_math(model, tokenizer, lab, spaced, final))}
        if not final:
            results['api'] = list(_apis(model, tokenizer, lab, spaced))
            results['reviews'] = list(_contrasts(model, tokenizer, reviews(lab, training=False), spaced, 2))
            results['inference'] = list(_contrasts(model, tokenizer, entailment(lab, training=False), spaced, 3))
    for group, rows in results.items():
        counts = Counter(k for row in rows for k, v in row.items() if v is True)
        print(group, len(rows), dict(counts))
    report = {'sha256': _sha256(checkpoint), 'spaced': spaced, **results}
    with path.open('x') as f:
        json.dump(report, f)
    print('TRANSFER', path, sha256(path.read_bytes()).hexdigest()[:12], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--spaced', action='store_true')
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    score(args.lab, args.checkpoint, args.spaced, args.final)
