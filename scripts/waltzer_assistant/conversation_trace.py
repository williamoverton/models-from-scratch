"""Trace the student's END_THINK probabilities on its own sampled history, without changing its draws.

uv run --locked python scripts/waltzer_assistant/conversation_trace.py \
    "$student" "$course/dev.jsonl" "$course/stop.jsonl" --cases 2 4
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
from conversation_eval import sample
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256


@dataclass(frozen=True, kw_only=True)
class Observed(ReplySettings):
    """Record one row per real CUDA graph step without another random draw or host fence."""

    close: int
    cursor: torch.Tensor
    trace: torch.Tensor

    def draw(self, scores, generator, out):
        """Measure the legal, top-k and final nucleus probabilities at the same prefix."""
        super().draw(scores, generator, out)
        raw = scores.softmax(1)[:, self.close]
        values, ids = scores.topk(self.top_k, dim=1)
        mass = (values / self.temperature).softmax(1)
        selected = ids == self.close
        top = (mass * selected).sum(1)
        mass[:, 1:].masked_fill_(mass[:, :-1].cumsum(1) >= self.top_p, 0.)
        nucleus = (mass * selected).sum(1) / mass.sum(1)
        point = torch.stack((out[:, 0].float(), raw, top, nucleus), dim=1)
        self.trace.index_copy_(0, self.cursor, point)
        self.cursor.add_(1)

    def summary(self, tokenizer):
        """Ignore speculation after the close. Report repetition statistics, not the text."""
        points = self.trace[:int(self.cursor.item())].tolist()
        if points[0][0] != tokenizer.control_token_ids['<THINK>']:
            return {'opened': False}
        span = []
        for point in points[1:]:
            span.append(point)
            if point[0] == self.close:
                break
        closed = bool(span) and span[-1][0] == self.close
        pieces = [int(p[0]) for p in span if p[0] != self.close]
        result = {'opened': True, 'closed': closed, 'pieces': len(pieces)}
        if pieces:
            token, count = Counter(pieces).most_common(1)[0]
            result.update(dominant_count=count, dominant_whitespace=tokenizer.vocabulary[token].isspace(),
                          longest_run=max(sum(1 for _ in run) for _, run in groupby(pieces)))
            for size in (4, 16):
                windows = range(len(pieces) - size + 1)
                distinct = len({tuple(pieces[i:i + size]) for i in windows})
                result[f'repeated_{size}'] = len(windows) - distinct
        for column, name in enumerate(('raw', 'top_k', 'nucleus'), 1):
            probs = [p[column] for p in span]
            result[name] = {'nonzero': sum(p > 0 for p in probs), 'sum': sum(probs), 'peak': max(probs, default=0.)}
        result['raw_excluded'] = sum(p[1] for p in span if not p[3])
        return result


def main():
    """Inspect specified one-based fixed-history cases with the conversation evaluation seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('prompts', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--cases', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if args.checkpoint.name == 'latest.pt' or args.report.exists():
        parser.error('Use a frozen checkpoint and a new report path')
    requested = set(args.cases)
    with args.prompts.open() as stream:
        cases = {i: json.loads(line) for i, line in enumerate(stream, 1) if i in requested}
    if requested != cases.keys():
        parser.error('Case outside the supplied panel')
    assistant = Assistant.from_checkpoint(args.checkpoint)
    tokenizer = assistant.tokenizer
    identity = {'checkpoint': _sha256(args.checkpoint), 'prompts': _sha256(args.prompts), 'seed': 73027}
    with args.report.open('x') as out:
        for i, case in cases.items():
            observed = Observed(close=tokenizer.control_token_ids['<END_THINK>'],
                                cursor=torch.zeros(1, dtype=torch.long, device='cuda'),
                                trace=torch.empty((assistant.model.embeddings.context_length + 1, 4), device='cuda'))
            row = sample(assistant, case, identity['seed'], False, observed)
            metrics = observed.summary(tokenizer) if observed.cursor.item() else {}
            print('TRACE', i, row['finish'], metrics, flush=True)
            print(json.dumps({'identity': identity, 'case': i, 'stats': metrics, 'sample': row}, allow_nan=False),
                  file=out, flush=True)


if __name__ == '__main__':
    main()
