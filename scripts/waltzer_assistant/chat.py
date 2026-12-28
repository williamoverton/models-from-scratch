"""Chat with a local Waltzer assistant on CUDA, without tools.

uv run --locked python scripts/waltzer_assistant/chat.py [checkpoint.pt]
"""

import argparse
from pathlib import Path

from tool_calling.inference import Assistant, ReplySettings

DEFAULT_CHECKPOINT = Path('trained-models/waltzer/assistant-think-20261225/focus-tool-direct/step-6000.pt')


def chat(assistant: Assistant, settings: ReplySettings) -> None:
    """Own the conversation here, not on the model shared by inference requests."""
    messages = []
    print('Waltzer ready. /reset clears the conversation. /quit exits.')
    while True:
        text = input('You: ')
        command = text.strip()
        if not command:
            continue
        if command == '/quit':
            return
        if command == '/reset':
            messages.clear()
            print('Conversation cleared.')
            continue

        messages.append({'role': 'user', 'content': text})
        try:
            response = assistant.reply(messages, settings=settings)
        except (ValueError, FloatingPointError) as error:
            response = {'error': str(error)}

        # Don't feed a failed generation back as an assistant turn.
        if 'error' in response:
            messages.pop()
            print(f"No reply: {response['error']}. Try again or /reset.")
            continue
        messages.append({'role': 'assistant', 'content': response['content']})
        if 'thinking' in response:
            print(f"Waltzer: <THINK>{response['thinking']}<END_THINK>{response['content']}")
        else:
            print('Waltzer:', response['content'])


def main() -> None:
    """Validate sampling options before loading the CUDA checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('checkpoint', type=Path, nargs='?', default=DEFAULT_CHECKPOINT, help='Local assistant snapshot')
    parser.add_argument('--temperature', type=float, default=ReplySettings.temperature,
                        help='Sampling temperature; 0 picks the highest adjusted score')
    parser.add_argument('--top-k', type=int, default=ReplySettings.top_k, help='Number of candidate tokens')
    parser.add_argument('--top-p', type=float, default=ReplySettings.top_p, help='Probability mass to keep after top-k')
    parser.add_argument('--repetition-penalty', type=float, default=ReplySettings.repetition_penalty,
                        help='Penalty factor for recent answer tokens; 1 disables it')
    parser.add_argument('--phrase-penalty', type=float, default=ReplySettings.phrase_penalty,
                        help='Logit cost per repeated four-token phrase across replies; 0 disables it')
    parser.add_argument('--copy-weight', type=float, default=ReplySettings.copy_weight,
                        help='Copy odds relative to the vocabulary: 0 disables copying, 100 is normal, 200 doubles the odds')
    parser.add_argument('--max-new-tokens', type=int,
                        help='Optional shorter limit including thinking and stop; otherwise use the remaining context')
    parser.add_argument('--seed', type=int, help='Repeatable per-request seed')
    parser.add_argument('--spaced', action='store_true', help='Use word boundaries for a pre-THINK checkpoint')
    args = parser.parse_args()
    try:
        settings = ReplySettings(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                 repetition_penalty=args.repetition_penalty, phrase_penalty=args.phrase_penalty,
                                 copy_weight=args.copy_weight, max_new_tokens=args.max_new_tokens, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))

    print(f'Loading {args.checkpoint} ...')
    assistant = Assistant.from_checkpoint(args.checkpoint, spaced=args.spaced)
    chat(assistant, settings)


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
