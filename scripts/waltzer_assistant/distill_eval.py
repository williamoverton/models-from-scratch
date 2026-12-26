"""Greedy transfer development panel. No supplied plans, tools or corrected histories.

uv run --locked python scripts/waltzer_assistant/distill_eval.py "$parent" "$child" --limit 2
Omit --limit for all 24 pairs per family. A pair passes only if every reply in
both conversations is exact. Blocked follow-ups stay in the denominator.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import rollouts
from cf_plan import _key, prefix
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

WORDS = ['fern', 'kite', 'drum', 'rope', 'plum', 'bell', 'moon', 'pine', 'boat', 'hill', 'coin', 'rose',
         'seal', 'boot', 'lamp', 'bird', 'lake', 'mint', 'gate', 'fish', 'rain', 'wool', 'star', 'leaf']
NAMES = ['Pia', 'Sol', 'Max', 'Uma', 'Tom', 'Kit', 'Ann', 'Val', 'Eli', 'Zoe', 'Fox', 'Lou',
         'Ben', 'Roy', 'Amy', 'Jan', 'Sam', 'Joy', 'Tim', 'Fay', 'Leo', 'May', 'Dan', 'Eve']
BUDGET = 64


def scenarios(i, flip):
    """Change a fact or instruction, leaving irrelevant details fixed within each pair."""
    a, b, c = WORDS[i], WORDS[i - 7], WORDS[i - 13]
    x, y, z = NAMES[i], NAMES[i - 5], NAMES[i - 11]
    first, last = (c, a) if flip else (a, c)
    start, end = ('last', 'first') if flip else ('first', 'last')
    yield 'switch', [
        (f'Here are three tags: {a}, {b}, {c}. Copy only the {start} tag.', first),
        (f'Change the rule. Give only the {end} tag in square brackets, no spaces.', f'[{last}]'),
    ]
    yield 'topic', [
        ((f'My locker has a {first} sticker and my desk has a {last} sticker. '
          'Which sticker is on my desk? One word.'), last),
        (f'Quick detour: spell {b} in capital letters. Nothing else.', b.upper()),
        ('Back to the locker. Which sticker did I put there? Just the word.', first),
    ]
    yield 'reply', [
        ((f'Print these two words in {"reverse" if flip else "the same"} order, '
          f'with just a space between them: {a} {c}'), f'{first} {last}'),
        (f'Now type only this code: {i + 31}', str(i + 31)),
        ('What was the last word of your first reply? Just that word.', last),
    ]
    left, right = (z, x) if flip else (x, z)
    good = ['I loved it.', 'It was delicious!', 'Just what I wanted.', 'I really enjoyed it.'][i % 4]
    bad = ['I hated it.', 'It tasted awful!', 'Such a disappointment.', 'It was horrible.'][i % 4]
    pie, soup = (good, bad) if flip else (bad, good)
    person = y if i % 2 else x
    yield 'review', [
        (f'{x} on the pie: "{pie}" {y} on the soup: "{soup}" Who had the soup? Name only.', y),
        (f'Did {person} like their food? Answer YES or NO only.', 'YES' if flip != bool(i % 2) else 'NO'),
    ]
    yield 'space', [
        ((f'{y} stands just to the right of {left}. {right} stands just to the right of {y}. '
          f'Who is farthest to the {"right" if i % 2 else "left"}? Name only.'), right if i % 2 else left),
    ]
    yield 'time', [
        ((f'The {b} film ran after the {first} film but before the {last} film. '
          f'Which film ran {"first" if i % 2 else "last"}? Give its one-word title.'),
         first if i % 2 else last),
    ]
    yield 'compare', [
        ((f'{y} has fewer marbles than {right}. {right} owns {i + 3} books. '
          f'{left} has fewer marbles than {y}. Who has the {"fewest" if i % 2 else "most"} '
          'marbles? Just the name.'), left if i % 2 else right),
    ]
    count, sent, fresh = 13 + i % 9, 2 + i % 5, 1 + i // 4
    yield 'arithmetic', [
        ((f'{x} packed {count} rolls, gave {sent} to {y}, then '
          f'{"gave away" if flip else "baked"} {fresh} more. How many rolls does {x} '
          'have now? Digits only.'), str(count - sent + (-fresh if flip else fresh))),
    ]


def panel(limit):
    """Keep the same pair order and family coverage even for a small pilot."""
    groups = {}
    for i in range(limit):
        for family, chat in scenarios(i, False):
            groups.setdefault(family, []).append([chat])
        for family, chat in scenarios(i, True):
            groups[family][-1].append(chat)
    return groups


def held_out(tokenizer) -> set[bytes]:
    """Reserve every gold user boundary, including those outside a pilot subset."""
    keys = set()
    for pairs in panel(len(WORDS)).values():
        for pair in pairs:
            for chat in pair:
                messages = []
                for question, answer in chat:
                    messages.append({'role': 'user', 'content': question})
                    keys.add(_key(prefix(tokenizer, {'messages': messages, 'tools': []})))
                    messages.append({'role': 'assistant', 'content': answer})
    return keys


def evaluate(model, tokenizer, groups):
    """Batch by depth. A bad public answer enters history; a broken turn ends it."""
    results = {family: [[[] for chat in pair] for pair in pairs] for family, pairs in groups.items()}
    active = [(family, chat, rows, []) for family, pairs in groups.items()
              for pair, outputs in zip(pairs, results[family], strict=True)
              for chat, rows in zip(pair, outputs, strict=True)]
    while active:
        requests = []
        for _, chat, rows, messages in active:
            messages.append({'role': 'user', 'content': chat[len(rows)][0]})
            requests.append({'tools': [], 'messages': messages})
        turns = rollouts.predict(model, tokenizer, requests, limit=BUDGET)
        following = []
        for item, turn in zip(active, turns, strict=True):
            family, chat, rows, messages = item
            reply = turn.response.get('content')
            valid = bool(reply and reply.strip()) and not turn.called and 'error' not in turn.response
            expected = chat[len(rows)][1]
            # A recall question refers to the actual answer, even if its format was wrong.
            if family == 'reply' and len(rows) == 2:
                expected = rows[0]['reply'].split()[-1]
            rows.append({'reply': reply if valid else None, 'expected': expected, 'exact': valid and reply == expected,
                         'status': 'ok' if valid else 'malformed', 'planned': bool(turn.visible_start),
                         'tokens': len(turn.tokens), 'repeat': valid and any(reply == r['reply'] for r in rows)})
            if not valid:
                rows.extend({'status': 'blocked', 'exact': False} for _ in chat[len(rows):])
            elif len(rows) < len(chat):
                messages.append({'role': 'assistant', 'content': reply})
                following.append(item)
        active = following
    return results


def summarize(pairs, reference):
    """Count matched transitions at pair level and individual reply diagnostics."""
    def passed(pair):
        """Require both counterfactual trajectories, not just a lucky final guess."""
        return all(row['exact'] for chat in pair for row in chat)

    rows = [row for pair in pairs for chat in pair for row in chat]
    changes = [(passed(old), passed(new)) for old, new in zip(reference, pairs, strict=True)]
    followups = [row for pair in pairs for chat in pair for row in chat[1:]]
    return {'pairs': len(pairs), 'passed': sum(new for _, new in changes),
            'gains': changes.count((False, True)), 'losses': changes.count((True, False)),
            'turns': len(rows), 'exact': sum(r['exact'] for r in rows),
            'followups': len(followups), 'followup_exact': sum(r['exact'] for r in followups),
            'planned': sum(r.get('planned', False) for r in rows), 'repeats': sum(r.get('repeat', False) for r in rows),
            'malformed': sum(r['status'] == 'malformed' for r in rows), 'blocked': sum(r['status'] == 'blocked' for r in rows)}


def main():
    """Compare each checkpoint to the first, writing a create-only comparison report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--limit', type=int, default=len(WORDS), help='Pairs per family')
    args = parser.parse_args()
    if not 1 <= args.limit <= len(WORDS):
        parser.error(f'--limit must be between 1 and {len(WORDS)}')
    groups = panel(args.limit)
    digest = sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
    lab = args.checkpoints[0].parent.parent
    runs = []
    for path in args.checkpoints:
        if path.name == 'latest.pt':
            parser.error('Compare frozen step-N.pt checkpoints, not a moving latest.pt')
        identity = _sha256(path)
        model, tokenizer = load_assistant(lab, path)
        results = evaluate(model, tokenizer, groups)
        del model
        reference = runs[0]['results'] if runs else results
        print(path, identity)
        counts = {}
        for family, pairs in results.items():
            counts[family] = summarize(pairs, reference[family])
            print(family, counts[family])
        runs.append({'checkpoint': str(path), 'sha256': identity, 'counts': counts, 'results': results})
    models = sha256(''.join(str(run['sha256']) for run in runs).encode()).hexdigest()
    output = lab / 'reports' / f'distill-dev-{args.limit}-{digest[:16]}-{models[:16]}.json'
    output.parent.mkdir(exist_ok=True)
    report = {'panel_sha256': digest, 'limit': args.limit, 'budget': BUDGET, 'panel': groups, 'runs': runs}
    rendered = json.dumps(report, indent=2)
    if output.exists():
        if output.read_text() != rendered:
            raise ValueError(f'Another comparison already exists: {output}')
    else:
        with output.open('x') as stream:
            stream.write(rendered)
    print(output)


if __name__ == '__main__':
    main()
