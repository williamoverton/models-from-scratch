"""Rescore a saved SQuAD run without discarding the strict application metric.

uv run --locked python scripts/waltzer_assistant/focus_spans.py "$fork/reports/"focus-passages-*.json
"""

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

PUNCTUATION = str.maketrans('', '', string.punctuation)


def _words(text):
    """Use SQuAD's English case, punctuation, article and whitespace normalization."""
    return re.sub(r'\b(a|an|the)\b', ' ', text.lower().translate(PUNCTUATION)).split()


def _match(answer, reference):
    """Measure overlap with one annotated span, counting repeated words at most once each."""
    expected = _words(reference)
    exact = answer == expected
    if not answer or not expected:
        return exact, float(exact)
    common = sum((Counter(answer) & Counter(expected)).values())
    return exact, 2 * common / (len(answer) + len(expected))


def _spans(rows):
    """Abstention stays literal. A missing reply or abstention never earns span credit."""
    counts = Counter()
    for row in rows:
        if row['missing']:
            counts.update(missing=1, correct_unknown=row['ok'])
            continue
        counts.update(answerable=1, literal=row['ok'], false_unknown=row['false_unknown'])
        if row['invalid'] or row['false_unknown']:
            continue
        reply = row['reply']
        words = _words(reply)
        scores = [_match(words, text) for text in row['targets']]
        counts.update(trimmed=reply.strip() in row['targets'], normalized=any(em for em, _ in scores),
                      f1=max(f1 for _, f1 in scores))
    counts['f1'] = round(100 * counts['f1'] / counts['answerable'], 1)
    return dict(counts)


def report(paths):
    """Compare only identical panels. The second and third questions also appear as follow-ups."""
    panel = None
    for path in paths:
        result = json.loads(path.read_bytes())
        if panel is not None and panel != result['panel']:
            raise ValueError(f'Cannot compare different source panels: {path}')
        panel = result['panel']
        matched = [row for i, row in enumerate(result['direct']) if i % 3]
        for direct, follow in zip(matched, result['follow'], strict=True):
            if (direct['group'], direct['targets']) != (follow['group'], follow['targets']):
                raise ValueError(f'Follow-ups do not match standalone questions: {path}')
        print(path.stem, 'direct', _spans(result['direct']), 'matched', _spans(matched),
              'follow', _spans(result['follow']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    report(parser.parse_args().paths)
