"""Score read-only functions on literal spans from Schema-Guided Dialogue (SGD).

uv run --locked python scripts/waltzer_assistant/dialogue_calls.py "$checkpoint"
Rastogi et al. (AAAI 2020), Google SGD dev, CC BY-SA 4.0. Adaptation: read-only
three-option menus, span-valued arguments, and counterfactual location histories.
https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from zipfile import ZipFile

import torch
from score_assistant import autocast, call_scores
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

_ARCHIVE = '19da4aa3159d113a073ae1bce75ae46c290323d73e512df7d58c8e616dc776b9'
_LOCATIONS = {'area', 'city', 'city_of_event', 'location', 'from_location', 'to_location',
              'origin_city', 'destination_city'}


def _first(dialogue):
    """Stop at the first recorded service use; no service results or later turns are visible."""
    for i, turn in enumerate(dialogue['turns']):
        for frame in turn['frames']:
            if 'service_call' in frame:
                call = frame['service_call']
                return (frame['service'], call['method']), call['parameters'], dialogue['turns'][:i]


def _spans(service, parameters, prefix):
    """Keep only values linked both to the recorded call and a literal user span."""
    slots = {}
    for i, t in enumerate(prefix):
        if t['speaker'] != 'USER':
            continue
        for frame in t['frames']:
            if frame['service'] != service:
                continue
            for act in frame['actions']:
                k = act['slot']
                if act['act'] != 'INFORM' or k not in parameters or len(act['values']) != 1:
                    continue
                if act['canonical_values'] != [parameters[k]]:
                    continue
                span = re.search(r'(?<!\w)' + re.escape(act['values'][0]) + r'(?!\w)', t['utterance'], re.IGNORECASE)
                if span:
                    slots[k] = (i, span[0])
    return slots


def _source(lab):
    """Use only the original development split. No transactional calls, defaults or guessed values."""
    path = lab / 'external/sgd-e852981ae349.zip'
    if _sha256(path) != _ARCHIVE:
        raise ValueError('Unexpected SGD archive')
    with ZipFile(path) as archive:
        folder = archive.namelist()[0] + 'dev/'
        intents = {(s['service_name'], f['name']): f for s in json.loads(archive.read(folder + 'schema.json'))
                   for f in s['intents'] if not f['is_transactional']}
        for file in sorted(n for n in archive.namelist() if n.startswith(folder + 'dialogues_')):
            for d in json.loads(archive.read(file)):
                first = _first(d)
                if not first:
                    continue
                key, params, prefix = first
                if key not in intents or not 1 <= len(params) <= 3:
                    continue
                service, method = key
                intent = intents[key]
                if not set(intent['required_slots']).issubset(params):
                    continue
                spans = _spans(service, params, prefix)
                if spans.keys() != params.keys():
                    continue
                messages = [{'role': 'user' if t['speaker'] == 'USER' else 'assistant',
                             'content': t['utterance']} for t in prefix]
                signature = (service, method, intent['description'], tuple(sorted(params)))
                yield d['dialogue_id'], signature, messages, spans


def _relocate(messages, slots, places, rng):
    """Substitute just one early location. Keep the last assistant question and user reply fixed."""
    history = ' '.join(m['content'] for m in messages).casefold()
    for k, (turn, old) in slots.items():
        if k not in _LOCATIONS or turn >= len(messages) - 2 or history.count(old.casefold()) != 1:
            continue
        choices = [p for p in sorted(places[k]) if p.casefold() not in history]
        if not choices:
            continue
        loc = rng.choice(choices)
        changed = messages.copy()
        changed[turn] = {'role': 'user', 'content': messages[turn]['content'].replace(old, loc)}
        return changed, {**slots, k: (turn, loc)}


def _case(menu, tool, messages, slots):
    """Expose arguments in declared order; keep the recorded spelling, including relative dates."""
    call = {'name': tool['name'], 'arguments': [slots[k][1] for k in tool['parameters']]}
    return spaced_case({'tools': menu, 'messages': [*messages, {'role': 'assistant', 'tool_call': call}]})


def panel(lab):
    """Specialize optional signatures to observed fields, including both distractors at the same arity."""
    examples = list(_source(lab))
    signatures, places = defaultdict(set), defaultdict(set)
    for _, sig, _, slots in examples:
        signatures[len(slots)].add(sig)
        for k, (_, value) in slots.items():
            if k in _LOCATIONS and re.fullmatch('[A-Z][a-z]+(?: [A-Z][a-z]+)?', value):
                places[k].add(value)
    for uid, sig, messages, slots in examples:
        rng = Random('sgd-menu:' + uid)
        pool = sorted(signatures[len(slots)])
        rng.shuffle(pool)
        names, services, menu = set(), set(), []
        for service, method, desc, fields in [sig, *pool]:
            if method in names or service in services:
                continue
            names.add(method)
            services.add(service)
            menu.append({'name': method, 'parameters': rng.sample(fields, len(fields)), 'description': desc})
            if len(menu) == 3:
                break
        tool = menu[0]
        rng.shuffle(menu)
        original = _case(menu, tool, messages, slots)
        relocated = _relocate(messages, slots, places, rng)
        changed = _case(menu, tool, *relocated) if relocated else None
        yield {'id': uid, 'service': sig[0], 'turns': (len(messages) + 1) // 2, 'arity': len(slots),
               'earlier': any(i < len(messages) - 1 for i, _ in slots.values())}, original, changed


@torch.inference_mode()
def evaluate(checkpoint):
    """Require the operation, every argument in order and the execute marker. Never execute anything."""
    path = checkpoint.with_name(f'conversation-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    lab = checkpoint.parents[1]
    examples = list(panel(lab))
    model, tokenizer = load_assistant(lab, checkpoint)
    swaps = {i: c for i, (_, _, c) in enumerate(examples) if c}
    with autocast():
        front = call_scores(model, tokenizer, [x for _, x, _ in examples])
        back = call_scores(model, tokenizer, [{**x, 'tools': x['tools'][::-1]} for _, x, _ in examples])
        replacement = dict(zip(swaps, call_scores(model, tokenizer, swaps.values()), strict=True))
    counts, rows = Counter(), []
    for i, (x, y, (meta, _, _)) in enumerate(zip(front, back, examples, strict=True)):
        scores = {**x, 'both': x['call_exact'] and y['call_exact']}
        if i in replacement:
            scores['relocated'] = replacement[i]['call_exact']
            scores['sensitive'] = x['call_exact'] and scores['relocated']
        rows.append({**meta, **scores})
        counts.update(k for k, v in scores.items() if v)
    with path.open('x') as stream:
        json.dump({'sha256': _sha256(checkpoint), 'panel': sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest(),
                   'rows': rows}, stream)
    print('CONVERSATION', path, len(rows), len(swaps), counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    evaluate(parser.parse_args().checkpoint)
