"""Sample one decision per held-out history. Reuse the report path to resume.

uv run --locked python scripts/waltzer_assistant/open_trace_eval.py CHECKPOINT PANEL.jsonl REPORT.json --rows 32
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from shared import decoding
from tool_calling import framing, inference, turn
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256


def word_f1(text: str, reference: str) -> float | None:
    """Measure multiset word overlap, not factual accuracy or instruction following."""
    expected = Counter(re.findall(r'\w+', reference.casefold()))
    if not expected:
        return None
    actual = Counter(re.findall(r'\w+', text.casefold()))
    return 2 * (actual & expected).total() / (actual.total() + expected.total())


def sample(assistant: Assistant, case: dict, seed: int) -> dict:
    """Use chat framing and sampling, retaining token counts but no private text."""
    key = f"{seed}:{case['source']}:{case['id']}"
    draw = int.from_bytes(sha256(key.encode()).digest()[:8], 'big')
    request = {'tools': case['tools'], 'messages': case['messages']}
    prompt = framing.spaced_case(request) if assistant.spaced else request
    prefix = framing.format_prefix(assistant.tokenizer, prompt)
    response: dict
    try:
        result = assistant.sample_turn(prefix, case['tools'], ReplySettings(seed=draw))
    except (ValueError, FloatingPointError) as error:
        response = {'error': str(error)}
        started = closed = attempted = False
        generated = thought = None
    else:
        assert result.response is not None
        response = result.response
        closed = result.visible_start > 0
        started = closed or result.planning
        attempted = result.called
        generated = len(result.tokens)
        # Exclude both THINK delimiters, including only the opening one on timeout.
        thought = result.visible_start - 2 if closed else generated - 1 if started else 0

    target = case['target']
    expected = target.get('tool_call')
    proposal = response.get('tool_call')
    text = response.get('content')
    return {
        'id': case['id'], 'source': case['source'], 'seed': draw, 'target': target,
        'response': {k: v for k, v in response.items() if k in ('role', 'content', 'tool_call', 'error')},
        'generated_tokens': generated, 'thought_tokens': thought,
        'think_started': started, 'think_closed': closed, 'think_empty': closed and thought == 0,
        'call_attempted': attempted, 'valid_call': proposal is not None,
        'call_name_match': isinstance(proposal, dict) and proposal['name'] == expected['name'] if expected else None,
        'call_exact': proposal == expected if expected else None,
        'valid_answer': text is not None, 'nonempty_answer': bool(text and text.strip()),
        'word_f1': word_f1(text, target['content']) if expected is None and text is not None else None,
    }


def summary(rows: list[dict]) -> dict:
    """Keep answer and call denominators separate; overlap covers only scored text pairs."""
    answers = [r for r in rows if 'content' in r['target']]
    scores = [r['word_f1'] for r in answers if r['word_f1'] is not None]
    counts = {key: sum(bool(r[key]) for r in rows) for key in (
        'think_started', 'think_closed', 'think_empty', 'call_attempted', 'valid_call',
        'call_name_match', 'call_exact', 'valid_answer', 'nonempty_answer',
    )}
    return {
        'rows': len(rows), 'errors': sum('error' in r['response'] for r in rows), **counts,
        'call_targets': len(rows) - len(answers), 'answer_targets': len(answers),
        'valid_on_answer_targets': sum(r['valid_answer'] for r in answers),
        'nonempty_on_answer_targets': sum(r['nonempty_answer'] for r in answers),
        'word_f1_pairs': len(scores), 'mean_word_f1': sum(scores) / len(scores) if scores else None,
        'generated_tokens': sum(r['generated_tokens'] or 0 for r in rows),
        'thought_tokens': sum(r['thought_tokens'] or 0 for r in rows),
    }


def save(path: Path, report: dict, status: str) -> None:
    """Atomically publish a complete snapshot after each sampled decision."""
    groups = defaultdict(list)
    for row in report['examples']:
        groups[row['source']].append(row)
    report.update(status=status, total=summary(report['examples']),
                  by_source={source: summary(rows) for source, rows in groups.items()})
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(report, stream, ensure_ascii=False)
    Path(stream.name).replace(path)


def main() -> None:
    """Resume only when the inputs, sampler and evaluator still match."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--rows', type=int, help='Use the first N cases')
    parser.add_argument('--seed', type=int, default=120000)
    args = parser.parse_args()
    if args.rows is not None and args.rows < 1:
        parser.error('--rows must be positive')
    if args.report.resolve() in (args.checkpoint.resolve(), args.panel.resolve()):
        parser.error('Report must be separate from both inputs')
    identity = {'seed': args.seed, 'checkpoint_sha256': _sha256(args.checkpoint),
                'panel_sha256': _sha256(args.panel), 'evaluator_sha256': _sha256(Path(__file__)),
                'runtime': {m.__name__: _sha256(Path(m.__file__)) for m in (decoding, inference, framing, turn)}}
    report: dict = {'identity': identity, 'checkpoint': str(args.checkpoint), 'panel': str(args.panel), 'examples': []}
    if args.report.exists():
        report = json.loads(args.report.read_bytes())
        if report['identity'] != identity:
            parser.error('Existing report does not match these inputs or this evaluator')
    rows = report['examples']
    if args.rows is not None and len(rows) > args.rows:
        parser.error('Existing report exceeds --rows')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    assistant = None
    status = 'complete'
    try:
        with args.panel.open() as stream:
            for line in islice(stream, len(rows), args.rows):
                if assistant is None:
                    assistant = Assistant.from_checkpoint(args.checkpoint)
                row = sample(assistant, json.loads(line), args.seed)
                rows.append(row)
                save(args.report, report, 'running')
                print(len(rows), row['source'], row['id'], row['response'].get('error', 'stop'), flush=True)
    except KeyboardInterrupt:
        status = 'interrupted'
    save(args.report, report, status)
    print(status, json.dumps({'total': report['total'], 'by_source': report['by_source']}, indent=2))
    if status == 'interrupted':
        raise SystemExit(130)


if __name__ == '__main__':
    main()
