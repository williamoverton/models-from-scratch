"""Does Waltzer copy a plausible choice, and does that choice depend on the premise?

uv run --locked python scripts/waltzer_assistant/cause_text.py "$checkpoint"
Reserve --final for the frozen model. A mismatched stem measures agreement with the old key, not accuracy.
"""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from random import Random

import torch
from choice_score import causal
from score_assistant import answers
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _cases(root, final):
    """Rotate stems within each direction; keep alternatives, phrasing and answer positions fixed."""
    items = list(causal(root, final))
    rng = Random(4731)
    for kind in ('cause', 'effect'):
        source = [item for item in items if item[4] == kind]
        rng.shuffle(source)
        for item, other in zip(source, source[1:] + source[:1], strict=True):
            uid, stem, options, target, _ = item
            for question in (stem, other[1]):
                for pair in (options, options[::-1]):
                    prompt = f'{question}\nA. {pair[0]}\nB. {pair[1]}\nCopy the best option, without its letter.'
                    history = spaced_case({'tools': [], 'messages': [{'role': 'user', 'content': prompt}]})
                    yield uid, kind, options, target, history


@torch.inference_mode()
def evaluate(checkpoint, final):
    """Count only stopped, unforced responses matching the entire sentence, including punctuation."""
    name = 'cause-text-final' if final else 'cause-text'
    path = checkpoint.with_name(f'{name}-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    lab = checkpoint.parent.parent
    model, tokenizer = load_assistant(lab, checkpoint)
    cases = list(_cases(lab / 'external', final))
    with autocast():
        outputs = answers(model, tokenizer, [c[-1] for c in cases], budget=24)
    rows = []
    for group in batched(zip(cases, outputs, strict=True), 4, strict=True):
        (uid, kind, options, target, _), _ = group[0]
        picks = []
        for _, reply in group:
            text = reply['text'].strip()
            picks.append(options.index(text) if reply['stop'] and text in options else None)
        a, b, c, d = picks
        rows.append({'id': uid, 'kind': kind, 'picks': picks, 'target': target,
                     'valid': a is not None, 'valid_both': None not in (a, b),
                     'correct': a == target, 'both': a == b == target,
                     'unrelated_match': c == target, 'unrelated_both': c == d == target,
                     'flipped': None not in (a, c) and a != c})
    with path.open('x') as f:
        json.dump({'sha256': _sha256(checkpoint), 'rows': rows}, f)
    print('PHRASES', path, len(rows), Counter(k for row in rows for k, v in row.items() if v is True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.final)
