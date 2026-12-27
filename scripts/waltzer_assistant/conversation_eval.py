"""Sample real user requests with fixed history, optionally replaying users with Waltzer's own replies.

uv run --locked python scripts/waltzer_assistant/conversation_eval.py step-N.pt dev.jsonl report.json --rollout
"""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import monotonic

from shared import decoding
from tool_calling import inference
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256


def sample(assistant: Assistant, case: dict, seed: int, rollout: bool, settings: ReplySettings) -> dict:
    """Use identical per-turn draws across checkpoints and history modes. Stop on a failed turn."""
    supplied = case['messages']
    messages = [] if rollout else supplied[:-1]
    turns = []
    start = monotonic()
    while True:
        index = len(messages)
        messages.append(supplied[index])
        key = f"{seed}:{index // 2}:{case['id']}"
        turn_seed = int.from_bytes(sha256(key.encode()).digest()[:8], 'big')
        try:
            response = assistant.reply(messages, settings=replace(settings, seed=turn_seed))
        except (ValueError, FloatingPointError) as error:
            response = {'error': str(error)}
        text = response.get('content')
        # Record lengths, never include the thinking text in judgments or subsequent prompts.
        thinking = response.get('thinking')
        turns.append({
            'turn': index // 2, 'seed': turn_seed,
            'public_tokens_reencoded': len(assistant.tokenizer.encode(text)) if text is not None else None,
            'thinking_tokens_reencoded': (len(assistant.tokenizer.encode(thinking)) if thinking is not None
                                          else response.get('thinking_tokens_reencoded')),
            'thinking_complete': True if thinking is not None else response.get('thinking_complete'),
        })
        if 'error' in response or len(messages) == len(supplied):
            return {'id': case['id'], 'source': case['source'], 'messages': messages, 'reply': text,
                    'finish': 'error' if 'error' in response else 'stop', 'error': response.get('error'),
                    'reached_final_user': len(messages) == len(supplied), 'turns': turns,
                    'seconds': round(monotonic() - start, 3)}
        messages.append({'role': 'assistant', 'content': text})


def main() -> None:
    """Resume a matching prefix, saving each completed case before sampling the next one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('prompts', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=73027)
    parser.add_argument('--limit', type=int, help='Use the first N input cases; increase to extend a report')
    parser.add_argument('--rollout', action='store_true', help='Also replay follow-ups with model-generated history')
    parser.add_argument('--no-penalties', action='store_true', help='Sample without token or phrase repetition costs')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.checkpoint.name == 'latest.pt':
        parser.error('Use a frozen checkpoint, not latest.pt')
    with args.prompts.open() as stream:
        cases = [json.loads(line) for line in islice(stream, args.limit)]
    for case in cases:
        messages = case['messages']
        if len(messages) % 2 != 1 or any(m['role'] != ('user', 'assistant')[i % 2] for i, m in enumerate(messages)):
            parser.error('Expected alternating messages starting and ending with a user')

    settings = ReplySettings(repetition_penalty=1., phrase_penalty=0.) if args.no_penalties else ReplySettings()
    identity = {'checkpoint_sha256': _sha256(args.checkpoint), 'input_sha256': _sha256(args.prompts),
                'decoder': _sha256(Path(decoding.__file__)), 'assistant': _sha256(Path(inference.__file__)),
                'evaluator_sha256': _sha256(Path(__file__)), 'seed': args.seed, 'sampling': asdict(settings)}
    report: dict = {'identity': identity, 'fixed': [], 'rollouts': []}
    if args.output.exists():
        report = json.loads(args.output.read_bytes())
        if report['identity'] != identity or len(report['fixed']) > len(cases):
            parser.error('Existing report does not match this run or exceeds the requested limit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    assistant = None
    for mode in ('fixed', 'rollouts') if args.rollout else ('fixed',):
        panel = cases if mode == 'fixed' else [case for case in cases if len(case['messages']) > 1]
        results = report[mode]
        for case in islice(panel, len(results), None):
            if assistant is None:
                assistant = Assistant.from_checkpoint(args.checkpoint)
            result = sample(assistant, case, args.seed, mode == 'rollouts', settings)
            results.append(result)
            temporary.write_text(json.dumps(report, ensure_ascii=False))
            temporary.replace(args.output)
            print(mode, f'{len(results)}/{len(panel)}', result['finish'], result['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
