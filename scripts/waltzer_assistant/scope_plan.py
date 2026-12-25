"""Does learning the scope of a declaration transfer to new words and unfamiliar APIs?

uv run --locked python scripts/waltzer_assistant/scope_plan.py LAB
Start both short runs at named-words/step-10000.pt. Evaluation does not supply any examples.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random

from conversation_plan import _call
from lesson_plan import Plan, encode
from model_tokenizer.tokenizer import Tokenizer
from rebinding_plan import _pairs, _pool, _views
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_row

# Do not reuse the diagnostic's wording. Both orders must occur with every type of answer.
_ROLES = (('Can do: ', 'Cannot do: '), ('Provides: ', 'Not available: '),
          ('Handles: ', 'Does not handle: '), ('Supported: ', 'Unsupported: '),
          ('Use for: ', 'Never use for: '), ('Returns: ', 'Does not return: '))


def _scoped(case, trio, rng):
    """Mention the competitor under a negative clause, without changing arguments or expected answers."""
    tools = case['tools']
    positive, negative = rng.choice(_ROLES)
    reverse = rng.randrange(2)
    unsupported = [tool['description'] for tool in reversed(tools)]
    if 'tool_call' not in case['messages'][-1]:
        # A missing capability may itself be named as something a tool cannot do.
        unsupported[rng.randrange(2)] = next(t['description'] for text, t, _ in trio
                                            if text == case['messages'][0]['content'])
    menu = []
    for tool, other in zip(tools, unsupported, strict=True):
        clauses = positive + tool['description'], negative + other
        menu.append({**tool, 'description': ' '.join(reversed(clauses) if reverse else clauses)})
    return {**case, 'tools': menu}


def _batch(tokenizer, cases):
    """Keep the previous call boundary and no-operation text conventions."""
    stats = Counter()
    for case in cases:
        if 'tool_call' in case['messages'][-1]:
            yield _call(tokenizer, case, stats)
        else:
            yield spaced_row(tokenizer, 'decline', encode(tokenizer, case), stats)


def prepare(lab):
    """Use the parent's training pairs and equal target tokens, changing only the menu descriptions."""
    path = lab / 'named-words.jsonl'
    if _sha256(path) != json.loads(path.with_suffix('.json').read_bytes())['sha256']:
        raise ValueError('Parent training plan changed')
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    rng = Random(230591)
    pairs = list(_pairs(_pool(lab, tokenizer, rng), rng))
    rng.shuffle(pairs)
    # Only take from the 2,149 groups that were served to the parent. Rebind both arms afresh.
    rng = Random(16874)
    groups = rng.sample(pairs[-2149:], 800)
    slots = set(rng.sample(range(2000), len(groups)))
    with ExitStack() as stack, path.open() as stream:
        plain = Plan(lab, 'plain-scope', stack)
        scoped = Plan(lab, 'contrast-scope', stack)
        replay = ((key, rows) for key, rows in map(json.loads, stream) if key != 'routing')
        for step in range(2000):
            if step not in slots:
                key, rows = next(replay)
                plain.add(key, rows)
                scoped.add(key, rows)
                continue
            trio = groups.pop()
            cases = [anon for _, anon in _views(trio, rng)]
            changed = [_scoped(case, trio, rng) for case in cases]
            plain.add('routing', list(_batch(tokenizer, cases)), shared=False)
            scoped.add('routing', list(_batch(tokenizer, changed)), shared=False)
        if plain.shared.digest() != scoped.shared.digest() or plain.targets.digest() != scoped.targets.digest():
            raise ValueError('Means of comparison changed outside the declarations')
        plain.finish()
        scoped.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
