"""Extract short TinyGSM word problems as data, without importing or running generated code.

uv run --locked python scripts/waltzer_assistant/school_problems.py "$lab"
Uses TinyGSM/TinyGSM 5049a784, train shard zero. Keep the source and derived rows local.
"""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from calculation_lessons import _OPERATORS
from ordinary_lessons import _SKIP
from qualitative_pairs import _UNSAFE
from tool_calling.prepare_data import _sha256

_DIGITS = re.compile(r'\b[1-9]\d{0,2}\b')
_NAME = r'[A-Za-z][A-Za-z_0-9]*'
_VALUE = rf'(?:{_NAME}|[1-9]\d{{0,2}})'
_ASSIGN = re.compile(rf'({_NAME})\s*=\s*({_VALUE})(?:\s*(//|[-+*/])\s*({_VALUE}))?')
_AVOID = re.compile(r'[%<>]|\d[.,]\d|\d:|\b(?:twice|half|third|double|ratio|average|percent|probability|'
                    r'fractions?|integers?|remainder|discount|equation|inclusive|excluding|perimeter|radius|'
                    r'square|volume|decimal|triangle|rent|age|years?|months?|weeks?|times as|workers?|'
                    r'combined rate|work(?:ing)? together|working alone|both work|faster|slower|opposite|directions?|'
                    r'two|three|four|five|six|seven|eight|nine|ten|twelve|dozen|triple|quadruple|halfway|'
                    r'same (?:amount|number|quantity|as)|times (?:more|less|greater)|individually|at least|'
                    r'mow|refill|an extra|cube|in parallel|simultaneously|to each of|(?:finish|complete) (?:a|the) (?:job|task)|'
                    r'sally|question|the (?:a|an)|\d+ other|\d+ more \w+ (?:on|the next)|around|approximately)\b',
                    re.IGNORECASE)
_HINT = {
    '+': re.compile(r'altogether|in all|in total|total|together|combined|sum|now', re.IGNORECASE),
    '-': re.compile(r'left|remain|more|fewer|less|spent|change|difference|still|need|away|short', re.IGNORECASE),
    '*': re.compile(r'\beach\b|\bevery\b|\bper\b|\bin (?:a|one)\b', re.IGNORECASE),
    '/': re.compile(r'each|per |evenly|equal|split|divide|share|how many (?:hours|days|minutes)|groups of', re.IGNORECASE),
}
_SHARD = 'd389393b96571894c1ace3510c0767334db04bb367cd8864506349158dbaf96e'


def _expression(code):
    """Recognize only scalar assignments and a single binary operator; return its literal operands."""
    if len(code) > 800 or not code.startswith('def simple_math_problem() -> int:'):
        return None
    doc = code.partition('\n')[2].lstrip()
    if doc[:3] not in ('"""', "'''"):
        return None
    body = doc[3:].partition(doc[:3])[2].strip().splitlines()
    if not body or body[-1].strip() != 'return result':
        return None
    assignments = {}
    expression = None
    for line in body[:-1]:
        if not line.strip():
            continue
        match = _ASSIGN.fullmatch(line.strip())
        if not match:
            return None
        name, left, op, right = match.groups()
        if name in assignments:
            return None
        a = assignments.get(left, left)
        if op:
            b = assignments.get(right, right)
            if expression or not a.isdigit() or not b.isdigit():
                return None
            expression = (op[0], int(a), int(b))
            assignments[name] = 'answer:'
        else:
            assignments[name] = a
    return expression if assignments.get('result') == 'answer:' else None


def problem(row):
    """Require the exact two numbers in the text, integer arithmetic and a compatible language cue."""
    question = ' '.join(row['question'].removeprefix('Student:').split())
    if not 38 <= len(question) <= 230 or question.count('?') != 1 or not question.endswith('?'):
        return None
    # The upstream export contains truncated initial names, markdown stubs and repeated speaker labels.
    if not question[0].isupper() or any(c in question for c in ':`{}[]*_'):
        return None
    numbers = _DIGITS.findall(question)
    if len(numbers) != 2 or numbers[0] == numbers[1] or numbers != re.findall(r'\d+', question):
        return None
    if _AVOID.search(question) or _SKIP.search(question) or _UNSAFE.search(question):
        return None
    expr = _expression(row['code'])
    if not expr:
        return None
    op, a, b = expr
    if {str(a), str(b)} != set(numbers) or not _HINT[op].search(question):
        return None
    if (op == '/' and a % b) or (op in '*/' and min(a, b) == 1):
        return None
    answer = _OPERATORS[op][0](a, b)
    if not 0 < answer <= 5000:
        return None
    return question, op, a, b


def pattern(text):
    """De-duplicate digit-substituted and punctuation-only variants, irrespective of case."""
    return ' '.join(re.findall(r'[a-z]+|#', re.sub(r'\d+', '#', text.casefold())))


def prepare(lab):
    """Filter by fingerprints, without reading benchmark answers or selecting on held performance."""
    source = lab / 'external/tinygsm/data/train-00000-of-00017.parquet'
    if _sha256(source) != _SHARD:
        raise ValueError('Unexpected TinyGSM source')
    held = set()
    for split in ('train', 'test'):
        path = lab / f'external/svamp/data/{split}-00000-of-00001.parquet'
        for row in pq.read_table(path, columns=['Body', 'Question']).to_pylist():
            held.add(pattern(row['Body'] + ' ' + row['Question']))
    for row in pq.read_table(lab / 'external/gsm8k/main/test-00000-of-00001.parquet', columns=['question']).to_pylist():
        held.add(pattern(row['question']))
    counts, unique, output = Counter(), set(), []
    for batch in pq.ParquetFile(source).iter_batches(4096):
        for row in batch.to_pylist():
            item = problem(row)
            if not item:
                continue
            key = pattern(item[0])
            if key in held:
                counts['overlap'] += 1
            elif key in unique:
                counts['duplicate'] += 1
            else:
                unique.add(key)
                counts[item[1]] += 1
                output.append(item)
    data = json.dumps(output, ensure_ascii=True, separators=(',', ':')).encode()
    with (lab / 'school.json').open('xb') as f:
        f.write(data)
    print('SCHOOL', len(output), counts, sha256(data).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
