"""Isolate tool selection from spelling names and formatting arguments."""

from collections import defaultdict
from itertools import batched, combinations, permutations, product
from math import isfinite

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


def _requests(cases):
    """Match a second request to a different action, not to a temporary alias."""
    by_action = defaultdict(list)
    catalogs = []
    for index, case in enumerate(cases):
        schema = case['execution']['schema_id']
        tools, messages = case['tools'], case['messages']
        if (schema.startswith(('probe/', 'stack-exchange/')) or len(tools) < 2
                or messages[0]['role'] != 'user' or 'tool_call' not in messages[1]):
            continue
        names = [t['name'] for t in tools]
        if len(set(names)) != len(names):
            raise ValueError('Ambiguous tool name in catalog')
        gold = names.index(messages[1]['tool_call']['name'])
        actions = [(schema, t['description'], len(t['parameters'])) for t in tools]
        catalogs.append((index, gold, actions))
        if actions.count(actions[gold]) == 1:
            by_action[actions[gold]].append(index)

    for index, gold, actions in catalogs:
        choices = [(j, k) for k, action in enumerate(actions) if k != gold and actions.count(action) == 1
                   for j in by_action[action] if cases[j]['messages'][0] != cases[index]['messages'][0]]
        requests = [(index, gold)]
        if choices:
            requests.append(choices[index % len(choices)])
        yield index, requests


def relevance_cases(cases, split):
    """Rank descriptions by how well each predicts the same plain-text request."""
    for index, requests in _requests(cases):
        descriptions = [tool['description'] for tool in cases[index]['tools']]
        for j, gold in requests:
            question = cases[j]['messages'][0]['content']
            # The continuation scorer expects the gold prefix first. No tool syntax.
            ordered = [descriptions[gold], *descriptions[:gold], *descriptions[gold + 1:]]
            choices = [(d + '\n\n', question) for d in ordered]
            yield 'original' if j == index else 'alternate', j, index, choices

    for place, readings in _stations(split):
        for i, (name, reading, *_) in enumerate(readings):
            questions = {
                'literal': _QUESTIONS[split][0].format(reading=reading, place=place),
                'paraphrase': _PARAPHRASES[split][name].format(place=place),
            }
            for style, question in questions.items():
                yield style, name, place, [
                    (f'Current {readings[j][1]} at a station.\n\n', question) for j in (i, 1 - i)
                ]


def _branches(tokenizer, tools, question, gold):
    """Only score positions where two legal names diverge along the gold path."""
    controls = tokenizer.control_token_ids
    prefix = format_prompt(tokenizer, question, tools)
    prefix.append(controls['<TOOL_CALL>'])
    # A terminator makes even a name that prefixes another name unambiguous.
    names = [tokenizer.encode(t['name']) + [controls['<DELIMETER>' if t['parameters'] else '<EXECUTE>']]
             for t in tools]
    target = names[gold]
    decisions = []
    for offset, token in enumerate(target):
        alternatives = {n[offset] for n in names if n[:offset] == target[:offset]} - {token}
        for other in sorted(alternatives):
            decisions.append((len(prefix) + offset - 1, token, other))
    last = decisions[-1][0] + 1
    return prefix + target[:last - len(prefix)], decisions


@torch.inference_mode()
def evaluate_catalogs(model, tokenizer, cases):
    """Would greedy decoding restricted to offered names choose the requested action?"""
    rows = []
    prompts = []
    for index, requests in _requests(cases):
        tools = cases[index]['tools']
        row = dict(index=index, requests=[j for j, _ in requests])
        rows.append(row)
        for key, catalog in (('original', tools), ('reversed', tools[::-1])):
            row[key] = [None] * len(requests)
            for i, (j, gold) in enumerate(requests):
                question = cases[j]['messages'][0]['content']
                ids, decisions = _branches(tokenizer, catalog, question, catalog.index(tools[gold]))
                if len(ids) > model.embeddings.context_length:
                    raise ValueError('Tool selection prompt exceeds the context length')
                prompts.append((torch.tensor(ids), decisions, row[key], i))

    # A strict win at every fork is equivalent to selecting the entire name.
    prompts.sort(key=lambda p: len(p[0]))
    margins = []
    with autocast():
        for batch in batched(prompts, 12):
            tokens = pad_sequence([p[0] for p in batch], batch_first=True).cuda()
            comparisons = [(j, *d) for j, (_, decisions, _, _) in enumerate(batch) for d in decisions]
            row, position, correct, other = torch.tensor(comparisons, device='cuda').T
            logits = model.scores(tokens, model.hidden(tokens), (row, position))
            ids = torch.arange(len(comparisons), device='cuda')
            margins.append(logits[ids, correct].float() - logits[ids, other].float())
    if prompts:
        values = iter(torch.cat(margins).tolist())
        for _, decisions, result, i in prompts:
            scores = [next(values) for _ in decisions]
            if not all(map(isfinite, scores)):
                raise FloatingPointError('Non-finite tool selection margin')
            result[i] = min(scores)
    return rows
