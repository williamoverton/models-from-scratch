"""Compare decisions on three menus for one user request. No functions are executed.

uv run --locked python scripts/waltzer_assistant/neighbour_score.py "$checkpoint"
"""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
from neighbour_panel import cases
from score_assistant import answers, autocast, call_scores
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _absence(reply):
    """Separate not calling from stopping with a plausible refusal, and save the actual wording."""
    text = reply['text'].strip()
    plausible = bool(re.search(r"can['’]t|cannot|couldn['’]t|unavailable|not available|don['’]t have|"
                               r"(?:have|is|there['’]s) no |unable|isn['’]t available|not able to|"
                               r"none of (?:these|the) tools|tools don['’]t (?:report|provide|include)",
                               text, re.IGNORECASE))
    return {'called': reply['called'], 'stopped': reply['stop'], 'text': text,
            'declines': reply['stop'] and plausible and not re.search(r'\d', text)}


def score(model, tokenizer, trios):
    """Require an exact forward and reversed proposal before crediting an entire trio."""
    offered, near, far = zip(*trios, strict=True)
    front = call_scores(model, tokenizer, offered)
    back = call_scores(model, tokenizer, [{**c, 'tools': c['tools'][::-1]} for c in offered])
    replies = answers(model, tokenizer, [{**c, 'messages': c['messages'][:-1]} for c in offered], budget=24)
    absent = answers(model, tokenizer, [{**c, 'messages': c['messages'][:1]} for c in (*near, *far)])
    for i, case in enumerate(offered):
        expected = case['messages'][-1]['content']
        a = _absence(absent[i])
        b = _absence(absent[i + len(offered)])
        result = replies[i]['stop'] and replies[i]['text'] == expected
        both = front[i]['call_exact'] and back[i]['call_exact']
        yield {**front[i], 'schema': case['execution']['schema_id'], 'both': both, 'value': result,
               'complete': front[i]['call_exact'] and result, 'near': a, 'far': b,
               'near_wrong': a['called'], 'far_wrong': b['called'],
               'both_sensitive': both and not a['called'] and not b['called'],
               'full': both and result and a['declines'] and b['declines']}


@torch.inference_mode()
def evaluate(checkpoint):
    """Keep one report per snapshot and fingerprint the full input, not just the questions."""
    output = checkpoint.with_name(f'neighbour-{checkpoint.stem}.json')
    if output.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    trios = [tuple(map(spaced_case, t)) for t in cases()]
    panel = sha256(json.dumps(trios, sort_keys=True).encode()).hexdigest()
    with autocast():
        rows = list(score(model, tokenizer, trios))
    with output.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'panel': panel, 'rows': rows}, stream)
    totals = Counter(k for row in rows for k, v in row.items() if v is True)
    print('NEIGHBOUR', output, len(rows), totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    evaluate(parser.parse_args().checkpoint)
