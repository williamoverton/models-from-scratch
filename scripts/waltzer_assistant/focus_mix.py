"""Mix the successful lessons and isolate the effect of teaching more operations.

uv run --locked python scripts/waltzer_assistant/focus_mix.py "$fork" --tools map --passages follow
Train the sparse and rich arms from the same frozen format checkpoint.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from random import Random

from focus_panel import held_out
from focus_plan import replay
from lesson_plan import Plan
from model_tokenizer import Tokenizer


def _public(row, controls):
    """Strip only the current turn's optional operation, preserving the exact stop token."""
    tokens = row['tokens']
    first = row['loss_mask'].index(True)
    if tokens[first] != controls['<THINK>']:
        return tokens
    last = tokens.index(controls['<END_THINK>'], first + 1)
    return tokens[:first] + tokens[last + 1:]


def _contrast(left, right, controls):
    """Require identical histories, public completions and target boundaries in both arms."""
    for a, b in zip(left, right, strict=True):
        if (a['loss_mask'].index(True) != b['loss_mask'].index(True)
                or _public(a, controls) != _public(b, controls)):
            raise ValueError('Operation comparison changed a prompt or a public answer')
    return left, right


def prepare(lab, tools, passages):
    """Interleave fixed-size groups without consulting any evaluation answers."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    held = held_out(lab)
    rng = Random(1466)

    def batches(name, *families, offset=0):
        """Keep the source's order and masks. Skip its nested review except on the old plans."""
        source = json.loads((lab / f'{name}.json').read_bytes())
        count = sum(v['updates'] for v in source['counts'].values()) - offset
        for kind, rows in replay(lab, tokenizer, held, name, offset, count):
            if not families or kind in families:
                yield rows

    paired = [
        ('service', 6, batches('focus-tool-direct', 'service'), batches('focus-tool-' + tools, 'service')),
        ('accounts', 4, batches('focus-role-sparse', 'accounts'), batches('focus-role-trace', 'accounts')),
    ]
    shared = [
        ('passage', 2, batches('focus-passage-' + passages, 'passage')),
        ('reading', 1, batches('focus-compact', 'opinions', 'recall')),
        ('routing', 2, batches('route-shuffle', offset=3000)),
        ('broad', 2, batches('broad-direct', offset=14700)),
        ('balances', 1, batches('ledger-subtotal', 'balances')),
    ]
    fixed, variable = (batches(name, 'motion') for name in ('focus-format', 'focus-contracts'))
    with ExitStack() as stack:
        plans = [Plan(lab, f'focus-mix-{tools}-{passages}-{kind}', stack) for kind in ('sparse', 'rich')]
        for _ in range(400):
            schedule = []
            for kind, n, sparse, rich in paired:
                for _ in range(n):
                    versions = _contrast(next(sparse), next(rich), tokenizer.control_token_ids)
                    schedule.append((kind, versions, False))
            for kind, n, stream in shared:
                for _ in range(n):
                    rows = next(stream)
                    schedule.append((kind, (rows, rows), True))
            # Alternate label regimes on disjoint batches of the same motion curriculum.
            for index in (0, 1):
                rows = (next(fixed), next(variable))[index]
                schedule.append(('motion', (rows, rows), True))
            rng.shuffle(schedule)
            for kind, versions, common in schedule:
                for plan, rows in zip(plans, versions, strict=True):
                    plan.add(kind, rows, shared=common)
        for plan in plans:
            plan.finish()
    print('MIX', tools, passages, '8000 updates per arm', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('--tools', choices=('map', 'mode'), required=True)
    parser.add_argument('--passages', choices=('single', 'follow'), required=True)
    args = parser.parse_args()
    prepare(args.lab, args.tools, args.passages)
