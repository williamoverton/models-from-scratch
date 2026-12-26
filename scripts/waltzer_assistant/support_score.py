"""Separate story memorization, renamed entities, and transfer to unseen rule systems.

uv run --locked python scripts/waltzer_assistant/support_score.py "$checkpoint"
This is a development evaluation, not an official benchmark score.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from zipfile import ZipFile

import torch
from foundation_data import turns
from score_assistant import _words, answers, autocast
from support_lessons import exercise, pools
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

_RENAME = {
    'mary': 'grace', 'sandra': 'eve', 'john': 'ravi', 'daniel': 'henry', 'bill': 'ivan', 'jeff': 'alan',
    'fred': 'max', 'julie': 'rose', 'winona': 'cora', 'jessica': 'alice', 'gertrude': 'vicky', 'emily': 'maya',
    'hallway': 'lobby', 'kitchen': 'cafe', 'garden': 'courtyard', 'bathroom': 'studio', 'office': 'garage',
    'bedroom': 'pantry', 'park': 'market', 'cinema': 'theatre', 'school': 'college',
    'apple': 'pear', 'football': 'hat', 'milk': 'juice', 'cat': 'rabbit', 'cats': 'rabbits',
    'mouse': 'bird', 'mice': 'birds', 'sheep': 'deer', 'wolf': 'fox', 'wolves': 'foxes',
    'box of chocolates': 'tin of biscuits', 'chocolate': 'biscuit', 'box': 'tray', 'chest': 'trunk',
    'suitcase': 'bag', 'container': 'crate',
}
_TERMS = re.compile(r'\b(?:' + '|'.join(_RENAME) + r')\b', re.IGNORECASE)


def _rename(text):
    """Change all mentions of each entity consistently, including the target answer."""
    def swap(match):
        """Preserve capitalization on the replacement."""
        word = match[0]
        new = _RENAME[word.lower()]
        return new.capitalize() if word[0].isupper() else new
    return _TERMS.sub(swap, text)


def proofs(lab):
    """Use one proved, one refuted and one undecidable claim about each development theory."""
    path = lab / 'external/proofwriter-dataset-V2020.12.3.zip'
    if _sha256(path) != 'bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26':
        raise ValueError('Unexpected ProofWriter distribution')
    rng = Random(841)
    seen = set()
    with ZipFile(path) as z:
        for depth in (0, 1, 2):
            with z.open(f'proofwriter-dataset-V2020.12.3/OWA/depth-{depth}/meta-dev.jsonl') as f:
                rows = list(map(json.loads, f))
            rng.shuffle(rows)
            used = 0
            for row in rows:
                theory = row['theory']
                if row['maxD'] != depth or len(theory) > 850 or theory in seen:
                    continue
                claims = defaultdict(list)
                for q in row['questions'].values():
                    label = str(q['answer']).lower()
                    if q['QDep'] == depth or label == 'unknown':
                        claims[label].append(q['question'])
                if len(claims) != 3:
                    continue
                seen.add(theory)
                for label in ('true', 'false', 'unknown'):
                    question = rng.choice(claims[label])
                    prompt = f'{theory}\nClaim: {question}\nUse only the above. Reply true, false or unknown.'
                    yield f'proof{depth}', used, label, turns('proof', [(prompt, label)])
                used += 1
                if used == 100:
                    break


def panel(lab):
    """Select the same full questions twice with a controlled vocabulary change."""
    _, dev = pools(lab)
    for k, rows in dev.items():
        for i, row in enumerate(rows[:100]):
            yield f'babi{k}', i, 'original', exercise(k, row, short=False)
            yield f'babi{k}', i, 'renamed', exercise(k, tuple(map(_rename, row)), short=False)
    yield from proofs(lab)


@torch.inference_mode()
def evaluate(checkpoint):
    """Save each stopped reply for pairing. Do not normalize the spelling of labels."""
    path = checkpoint.with_name(f'support-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    lab = checkpoint.parents[1]
    model, tokenizer = load_assistant(lab, checkpoint)
    items = list(panel(lab))
    digest = sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    histories = [spaced_case({**c, 'messages': c['messages'][:1]}) for *_, c in items]
    with autocast():
        responses = answers(model, tokenizer, histories, budget=14)
    rows = []
    hits = Counter()
    for (task, index, variant, example), reply in zip(items, responses, strict=True):
        ref = example['messages'][-1]['content']
        generated = reply['text']
        strict = task.startswith('proof') or ref in {'YES', 'NO', 'MAYBE'}
        ok = reply['stop'] and (generated == ref if strict else _words(generated) == _words(ref))
        hits[variant] += int(ok)
        rows.append({'task': task, 'index': index, 'variant': variant, 'reference': ref, 'ok': ok, **reply})
    with path.open('x') as f:
        json.dump({'sha256': _sha256(checkpoint), 'panel': digest, 'rows': rows}, f)
    print('SUPPORT', path, len(rows), hits, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    evaluate(parser.parse_args().checkpoint)
