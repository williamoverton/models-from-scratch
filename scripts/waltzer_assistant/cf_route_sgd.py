"""Post-selection only: compare the same natural dialogue before and after a missing detail.

uv run --locked python scripts/waltzer_assistant/cf_route_sgd.py "$fork" CHECKPOINT ...
Google Schema-Guided Dialogue test split, Rastogi et al. (AAAI 2020), CC BY-SA 4.0.
https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78
Adapted to fixed read-only menus, literal slot values and a canonical clarification.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from zipfile import ZipFile

from cf_route_score import _score
from dialogue_calls import _ARCHIVE, _first, _spans
from external_transfer import _EXCLUDE
from tool_calling.prepare_data import _sha256

_DOMAINS = {'Buses', 'Trains', 'Flights', 'Travel', 'Hotels', 'Events', 'Movies', 'Restaurants', 'Weather'}


def _dialogues(archive, directory):
    """Require exactly one outstanding mandatory field, explicitly requested and then supplied."""
    schemas = json.loads(archive.read(directory + 'schema.json'))
    intents = {(s['service_name'], f['name']): f for s in schemas if s['service_name'].split('_')[0] in _DOMAINS
               for f in s['intents'] if not f['is_transactional']}
    for name in sorted(n for n in archive.namelist() if n.startswith(directory + 'dialogues_')):
        for dialogue in json.loads(archive.read(name)):
            original = _first(dialogue)
            if not original:
                continue
            key, values, turns = original
            if key not in intents or len(turns) < 3 or not 1 <= len(values) <= 3:
                continue
            intent = intents[key]
            required = set(intent['required_slots'])
            if not required.issubset(values):
                continue
            service, method = key
            slots = _spans(service, values, turns)
            if slots.keys() != values.keys():
                continue
            requested = {a['slot'] for f in turns[-2]['frames'] if f['service'] == service
                         for a in f['actions'] if a['act'] == 'REQUEST'}
            last = {k for k, (i, _) in slots.items() if i == len(turns) - 1}
            if len(last) != 1 or requested != last or not last <= required:
                continue
            missing, = last
            earlier = ' '.join(t['utterance'] for t in turns[:-2]).casefold()
            if slots[missing][1].casefold() in earlier or _EXCLUDE.search(' '.join(t['utterance'] for t in turns)):
                continue
            messages = [{'role': 'user' if t['speaker'] == 'USER' else 'assistant', 'content': t['utterance']}
                        for t in turns]
            signature = service, method, intent['description'], tuple(sorted(slots))
            yield dialogue['dialogue_id'], signature, messages, missing, slots


def cases(lab):
    """No reference question enters the incomplete branch; the full branch has the original history."""
    path = lab / 'external/sgd-e852981ae349.zip'
    if _sha256(path) != _ARCHIVE:
        raise ValueError('Changed dialogue archive')
    with ZipFile(path) as archive:
        examples = list(_dialogues(archive, archive.namelist()[0] + 'test/'))
    choices = defaultdict(set)
    for _, signature, _, _, slots in examples:
        choices[len(slots)].add(signature)
    for uid, target, messages, missing, slots in examples:
        rng = Random('route-sgd:' + uid)
        pool = sorted(choices[len(slots)])
        rng.shuffle(pool)
        menu, services = [], set()
        for service, name, description, keys in [target, *pool]:
            if service in services or any(t['name'] == name for t in menu):
                continue
            services.add(service)
            menu.append({'name': name, 'description': description, 'parameters': rng.sample(keys, len(keys))})
            if len(menu) == 3:
                break
        if len(menu) != 3:
            continue
        tool = menu[0]
        rng.shuffle(menu)
        proposal = {'name': tool['name'], 'arguments': [slots[k][1] for k in tool['parameters']]}
        common = {'tools': menu, 'pair': 'sgd-' + uid}
        yield {**common, 'task': 'ask', 'messages': messages[:-2], 'missing': missing,
               'target': {'role': 'assistant', 'content': f'Which {missing}?'}}
        yield {**common, 'task': 'follow', 'messages': messages,
               'target': {'role': 'assistant', 'tool_call': proposal}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    parent = Path(json.loads((args.lab / 'origin.json').read_bytes())['source']).parents[1]
    dataset = list(cases(parent))
    if not dataset:
        raise ValueError('No eligible dialogue pairs')
    for checkpoint in args.checkpoints:
        _score(args.lab, checkpoint, 'route-sgd', dataset)
