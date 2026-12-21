"""Isolate question-dependent routing with interchangeable weather tool names."""

from itertools import combinations, permutations, product

import torch
from torch.nn.utils.rnn import pad_sequence

from scenarios import _PLACES, _QUESTIONS, _READINGS
from shared.precision import autocast
from tool_calling.framing import format_prompt


_ALIASES = ('read_1', 'read_2')
_PARAPHRASES = {
    'validation': {
        'temperature': 'How hot is it at {place}?',
        'wind': 'How fast is the air moving at {place}?',
        'humidity': 'How damp is the air at {place}?',
        'visibility': 'How far can I see at {place}?',
    },
    'confirmation': {
        'temperature': 'At {place}, how cold is it outside?',
        'wind': 'At {place}, how hard is the breeze blowing?',
        'humidity': 'At {place}, how much moisture is in the air?',
        'visibility': 'At {place}, how far into the distance can you see?',
    },
}


def _stations(split):
    """Cross held-out station components with balanced pairs of readings."""
    prefixes, suffixes = _PLACES[split]
    pairs = list(combinations(_READINGS, 2))
    # Rotate the six pairings so each sees all four suffixes and four prefixes.
    for offset, suffix in enumerate(suffixes.split()):
        for i, prefix in enumerate(prefixes.split()):
            yield f'{prefix} {suffix}', pairs[(i + offset) % len(pairs)]


@torch.inference_mode()
def evaluate_routing(model, tokenizer, split: str) -> list[dict]:
    """Score both intents per catalog. Aliases and margins follow pair order."""
    paraphrases = _PARAPHRASES[split]
    first, second = map(tokenizer.encode, _ALIASES)
    assert first[:-1] == second[:-1] == tokenizer.encode('read_')
    assert first[-1] != second[-1]
    call = [tokenizer.control_token_ids['<TOOL_CALL>'], *first[:-1]]
    rows = []
    differences = []
    for place, readings in _stations(split):
        pair = [reading[0] for reading in readings]
        questions = {
            'literal': [_QUESTIONS[split][0].format(reading=r[1], place=place) for r in readings],
            'paraphrase': [paraphrases[name].format(place=place) for name in pair],
        }
        prompts = []
        for aliases, order in product(permutations(_ALIASES), permutations(range(2))):
            tools = [
                {
                    'name': aliases[i], 'parameters': ['station'],
                    'description': f'Current {readings[i][1]} at a station.',
                }
                for i in order
            ]
            for style, texts in questions.items():
                rows.append({
                    'place': place, 'pair': pair, 'style': style,
                    'aliases': list(aliases), 'catalog': [aliases[i] for i in order],
                })
                for text in texts:
                    tokens = format_prompt(tokenizer, text, tools)
                    tokens.extend(call)
                    prompts.append(torch.tensor(tokens))

        ids = pad_sequence(prompts, batch_first=True).cuda()
        row = torch.arange(len(prompts), device='cuda')
        last = torch.tensor([len(p) - 1 for p in prompts], device='cuda')
        with autocast():
            logits = model.scores(ids, model.hidden(ids), (row, last))
        differences.append(logits[:, first[-1]].float() - logits[:, second[-1]].float())

    for record, deltas in zip(rows, torch.cat(differences).view(-1, 2).tolist(), strict=True):
        record['margins'] = [
            delta if alias == _ALIASES[0] else -delta
            for alias, delta in zip(record['aliases'], deltas, strict=True)
        ]
    return rows
