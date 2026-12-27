"""Measure transfer on the same complete teacher turns before training on them.

uv run --locked python scripts/waltzer_assistant/conversation_probe.py \
    "$lessons" "$report" "$parent" "$child/step-25.pt" --start 100 --count 16
"""

import argparse
import json
from pathlib import Path

import torch
from conversation_student import Lesson, _committed, _record
from shared.precision import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


@torch.inference_mode()
def measure(model, tokenizer, lesson):
    """Measure unpenalized text NLL and the probability of each phase change at its real prefix."""
    tokens = torch.as_tensor(lesson.tokens, device='cuda')
    inputs = tokens[:-1][None]
    start = lesson.start
    targets = tokens[start + 1:]
    close = int(lesson.ends[lesson.thinking_events - 1]) - 1
    transitions = (0, close, len(targets) - 1)
    ordinary = len(tokenizer.vocabulary)
    nll = torch.empty(len(targets), device='cuda')
    # Also look for the cost of making a boundary more likely: stopping too early.
    end_cost = torch.empty_like(nll)
    decisions = []
    with autocast():
        hidden = model.hidden(inputs)
        for positions in torch.arange(len(targets), device='cuda').split(192):
            indexes = (torch.zeros_like(positions), positions + start)
            scores = model.scores(inputs, hidden, indexes)
            nll[positions] = torch.nn.functional.cross_entropy(scores, targets[positions], reduction='none')
            marker = torch.where(positions <= close, targets[close], targets[-1])
            gap = scores.gather(1, marker[:, None]).flatten() - scores[:, :ordinary].logsumexp(1)
            end_cost[positions] = torch.nn.functional.softplus(gap)
        offsets = torch.tensor(transitions, device='cuda')
        logits = model.scores(inputs, hidden, (torch.zeros_like(offsets), offsets + start))
        # In a text-only conversation the valid alternatives are ordinary pieces and one boundary.
        choice = logits.gather(1, targets[offsets, None]).flatten()
        probabilities = (choice - torch.logaddexp(logits[:, :ordinary].logsumexp(1), choice)).exp()
        ranks = 1 + (logits[:, :ordinary] > choice[:, None]).sum(1)
        for probability, rank in zip(probabilities.tolist(), ranks.tolist(), strict=True):
            decisions.append({'p': probability, 'rank': rank})
    # EOD isn't legal on the first token after END_THINK. These are survival
    # probabilities on teacher prefixes, not lengths sampled from the student.
    survived = (-torch.stack((end_cost[1:close].sum(), end_cost[close + 2:-1].sum()))).exp().tolist()
    result = {'open': decisions[0], 'close': decisions[1], 'stop': decisions[2],
              'thinking_survival': survived[0], 'answer_survival': survived[1]}
    for name, span in (('thinking', nll[1:close]), ('answer', nll[close + 1:-1])):
        result[name] = len(span)
        result[name + '_nll'] = span.sum().item()
        # The first words have much less supplied teacher text to lean on.
        result[name + '_start'] = len(span[:16])
        result[name + '_start_nll'] = span[:16].sum().item()
    return result


def evaluate(path, lessons, manifest):
    """Refuse to mix a trained prefix into the next-wave panel."""
    checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if checkpoint['identity']['tokenizer'] != manifest['tokenizer']:
        raise ValueError('Different tokenizer')
    source = checkpoint['identity'].get('conversation')
    if source and source['manifest'] == manifest['digest'] and checkpoint['position'] > lessons[0][0]:
        raise ValueError(f'{path} already saw part of this panel')
    model, tokenizer = load_assistant(path.parents[1], path)
    rows = [dict(lesson=index, **measure(model, tokenizer, Lesson.load(data, tokenizer))) for index, data in lessons]
    summary = {k + '_nll': sum(row[k + '_nll'] for row in rows) / sum(row[k] for row in rows)
               for k in ('thinking', 'answer', 'thinking_start', 'answer_start') if any(row[k] for row in rows)}
    summary.update({k + '_p': sum(row[k]['p'] for row in rows) / len(rows) for k in ('open', 'close', 'stop')})
    summary['think_top50'] = sum(row['open']['rank'] <= 50 for row in rows)
    summary['close_top50'] = sum(row['close']['rank'] <= 50 for row in rows)
    for k in ('thinking_survival', 'answer_survival'):
        summary[k] = sum(row[k] for row in rows) / len(rows)
    print(path, summary, flush=True)
    return {'checkpoint': str(path), 'sha256': _sha256(path), 'summary': summary, 'rows': rows}


def main():
    """Bind every compared model to the same committed range of lessons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lessons', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--start', type=int, required=True, help='First unseen lesson index, zero based')
    parser.add_argument('--count', type=int, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or any(p.name == 'latest.pt' for p in args.checkpoints):
        parser.error('Choose a nonempty range and frozen checkpoints')
    info = args.lessons / 'manifest.json'
    manifest = dict(json.loads(info.read_bytes()), digest=_sha256(info))
    chains = _committed(args.lessons, args.start + args.count)
    lessons = [(i, _record(args.lessons, i, chains[i - 1] if i else bytes(32), chains)[0])
               for i in range(args.start, len(chains))]
    results = [evaluate(path, lessons, manifest) for path in args.checkpoints]
    with args.report.open('x') as out:
        json.dump({'manifest': manifest['digest'], 'prefix': chains[-1].hex(), 'models': results}, out,
                  allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
