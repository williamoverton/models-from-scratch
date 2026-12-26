"""Chat with a local Waltzer assistant on CUDA, without tools.

uv run --locked python scripts/waltzer_assistant/chat.py [checkpoint.pt]
"""

import argparse
from pathlib import Path

from reply import reply
from score_assistant import load

DEFAULT_CHECKPOINT = Path('trained-models/waltzer/assistant-think-20261225/focus-tool-direct/step-6000.pt')


def chat(checkpoint: Path) -> None:
    """Keep the model loaded and retain only completed exchanges in memory."""
    print(f'Loading {checkpoint} ...')
    model, tokenizer = load(checkpoint.parent.parent, checkpoint)
    messages = []
    print('Waltzer ready. /reset clears the conversation. /quit exits.')
    while True:
        text = input('You: ').strip()
        if not text:
            continue
        if text == '/quit':
            return
        if text == '/reset':
            messages.clear()
            print('Conversation cleared.')
            continue

        messages.append({'role': 'user', 'content': text})
        try:
            response = reply(model, tokenizer, {'tools': [], 'messages': messages}, spaced=False)
        except ValueError as error:
            response = {'error': str(error)}

        # Don't feed a failed generation back as an assistant turn.
        if 'error' in response:
            messages.pop()
            print(f"No reply: {response['error']}. Try again or /reset.")
            continue
        messages.append(response)
        print('Waltzer:', response['content'].strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?', default=DEFAULT_CHECKPOINT)
    try:
        chat(parser.parse_args().checkpoint)
    except (EOFError, KeyboardInterrupt):
        print()
