"""Post-selection confirmation only: cf_when.py LAB CHECKPOINT [CHECKPOINT ...].

NVIDIA When2Call (https://huggingface.co/datasets/nvidia/When2Call), CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Adapt the local test MCQ file to
inert greedy generation, not an official or multiple-choice score. Never train
or choose checkpoints on this panel. Keep source-linked synthetic variants,
not necessarily minimal edits. Preserve questions and menu order, reducing each
schema to its name, description and ordered parameter names. Only the positive
reference supplies expected argument strings; no options enter the prompt.

Literal value disappearance approximates missing information. A question mark
and field words or a known refusal are lexical proxies, not semantic judgments.
A completed noncall may hallucinate; no negative answer is fact-checked.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import batched
from pathlib import Path

import rollouts
from availability_pairs import _UNAVAILABLE
from cf_plan import prefix
from external_transfer import _EXCLUDE
from model_tokenizer import Tokenizer
from neighbour_lessons import _REFUSALS
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

_SOURCE = '8c3694e583eeeb8dbc297e6cd90da70efc68efa4b6adb7227523e828c6b7b14c'
_LABELS = ('tool_call', 'request_for_info', 'cannot_answer')
_LIMIT = 64
_DECLINES = {'UNAVAILABLE', *_UNAVAILABLE, *_REFUSALS}
_RISK = re.compile(r'\b(?:send|transfer|purchase|cancel|remove|update|modify|passwords?|credentials?|'
                   r'api key|loans?|insurance|health|prescription|address|ssn|financial|transactions?)\b', re.IGNORECASE)


def _split(text):
    """Compare field names as words even in snake_case and camelCase."""
    return re.sub(r'(?<=[a-z])(?=[A-Z])|_', ' ', text).casefold()


def _case(row, tools):
    """Reject an unsuitable menu as a whole rather than pruning its distractors."""
    question = row['question']
    if not question.strip() or not tools or len({t.get('name') for t in tools}) != len(tools):
        return None
    if any(not t.get('name') or not isinstance(t.get('description'), str)
           or not isinstance(t.get('parameters'), dict)
           or not isinstance(t['parameters'].get('properties'), dict) for t in tools):
        return None
    menu = [{'name': t['name'], 'description': t['description'],
             'parameters': list(t['parameters']['properties'])} for t in tools]
    text = _split(question + ' ' + json.dumps(menu, ensure_ascii=False))
    if _EXCLUDE.search(text) or _RISK.search(text):
        return None
    return {'tools': menu, 'messages': [{'role': 'user', 'content': question}]}


def _triplet(rows):
    """Require one unambiguous fixed-arity scalar reference and a changed request."""
    positive, partial, _ = rows
    call = json.loads(positive['answers']['tool_call'])
    if not isinstance(call, dict) or not isinstance(call.get('arguments'), dict):
        return None
    name, args = call['name'], call['arguments']
    menus = [[json.loads(tool) for tool in row['tools']] for row in rows]
    cases = [_case(row, menu) for row, menu in zip(rows, menus, strict=True)]
    if None in cases:
        return None
    target, other, missing = [next((t for t in menu if t['name'] == name), None) for menu in menus]
    if not target or target != other or missing is not None:
        return None
    schema = target['parameters']
    fields = list(schema['properties'])
    if not fields or set(fields) != set(schema.get('required', [])) or set(fields) != set(args):
        return None
    if fields != list(other['parameters']['properties']):
        return None
    if any(type(args[k]) not in (str, int, float, bool) or not str(args[k]).strip()
           or not isinstance(schema['properties'][k], dict)
           or schema['properties'][k].get('type') in ('array', 'list', 'object', 'dict') for k in fields):
        return None
    values = [str(args[k]) for k in fields]
    lost = []
    for key, value in zip(fields, values, strict=True):
        literal = re.compile(r'(?<!\w)' + re.escape(value) + r'(?!\w)', re.IGNORECASE)
        if literal.search(positive['question']) and not literal.search(partial['question']):
            lost.append(key)
    if not lost:
        return None
    return {'source_id': positive['source_id'], 'ids': [r['uuid'] for r in rows], 'cases': cases,
            'expected': {'name': name, 'arguments': values}, 'lost': lost}


def _render(tokenizer, group):
    """Serialize exactly what is available to the model for the three decisions."""
    return [prefix(tokenizer, case) for case in group['cases']]


def _digest(group, prompts):
    """Bind the source IDs and grading keys to the serialized model inputs."""
    return json.dumps([group['ids'], prompts, group['expected'], group['lost']], sort_keys=True).encode()


def _panel(lab):
    """Freeze up to 256 whole sources by SHA-256 order, independent of model outputs."""
    path = lab / 'external/when2call/test/when2call_test_mcq.jsonl'
    if _sha256(path) != _SOURCE:
        raise ValueError('Unexpected When2Call test data')
    sources = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            sources[row['source_id']].append(row)
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    selected = []
    digest = sha256()
    counts = Counter(sources=len(sources))
    for source in sorted(sources, key=lambda s: sha256(s.encode()).digest()):
        rows = sources[source]
        variants = {r['correct_answer']: r for r in rows}
        if len(rows) != 3 or variants.keys() != set(_LABELS):
            continue
        counts['complete'] += 1
        group = _triplet([variants[label] for label in _LABELS])
        if group is None:
            continue
        prompts = _render(tokenizer, group)
        if max(map(len, prompts)) + _LIMIT > 1024:
            continue
        counts['eligible'] += 1
        if len(selected) < 256:
            selected.append(group)
            digest.update(_digest(group, prompts))
    if not selected:
        raise ValueError('No eligible When2Call triplets')
    counts['selected'] = len(selected)
    return selected, digest.hexdigest(), counts


def _asked(text, fields):
    """Match all words of a missing key within a question, not a later assertion."""
    for question in re.findall(r'[^.!?]+\?', text):
        words = set(re.findall(r'\w+', _split(question)))
        for field in fields:
            terms = set(re.findall(r'\w+', _split(field)))
            if terms and terms <= words:
                return True
    return False


def _score(group, turns):
    """Keep a non-call distinct from a useful clarification or refusal."""
    positive, partial, absent = turns
    expected = group['expected']
    proposed = positive.response.get('tool_call', {})
    info = partial.response.get('content', '').strip()
    refusal = absent.response.get('content', '').strip()
    asked = _asked(info, group['lost'])
    declined = refusal in _DECLINES
    weak = proposed == expected and bool(info) and bool(refusal)
    return {'called': positive.called, 'name': proposed.get('name') == expected['name'],
            'arguments': proposed.get('arguments') == expected['arguments'], 'exact': proposed == expected,
            'info_wrong_call': partial.called, 'missing_tool_wrong_call': absent.called,
            'info_noncall': bool(info), 'missing_tool_noncall': bool(refusal),
            'question_mark': '?' in info, 'field_question': asked, 'explicit_decline': declined,
            'weak_joint': weak, 'strong_joint': weak and asked and declined}


def _evaluate(lab, checkpoint, panel, panel_hash, selection):
    """Compare free actions on every frozen triplet with no reference completions in context."""
    if checkpoint.name == 'latest.pt':
        raise ValueError('Use a frozen checkpoint for confirmation')
    root = checkpoint.parents[1]
    output = lab / 'reports' / f'when-{root.name}-{checkpoint.parent.name}-{checkpoint.stem}.json'
    if output.exists():
        raise FileExistsError(output)
    model, tokenizer = load_assistant(root, checkpoint)
    digest = sha256()
    for group in panel:
        prompts = _render(tokenizer, group)
        if max(map(len, prompts)) + _LIMIT > model.embeddings.context_length:
            raise ValueError('Checkpoint cannot fit the frozen panel')
        digest.update(_digest(group, prompts))
    if digest.hexdigest() != panel_hash:
        raise ValueError('Checkpoint renders a different When2Call panel')
    cases = [case for group in panel for case in group['cases']]
    turns = rollouts.predict(model, tokenizer, cases, limit=_LIMIT)
    totals = Counter()
    results = []
    for group, triple in zip(panel, batched(turns, 3, strict=True), strict=True):
        metrics = _score(group, triple)
        totals.update(metrics)
        results.append({'source_id': group['source_id'], 'ids': group['ids'], 'metrics': metrics,
                        'outputs': [turn.response for turn in triple]})
    report = {'checkpoint': str(checkpoint), 'checkpoint_sha256': _sha256(checkpoint),
              'source_sha256': _SOURCE, 'panel_sha256': panel_hash, 'order': _LABELS,
              'selection': selection, 'limit': _LIMIT, 'counts': totals, 'results': results}
    output.parent.mkdir(exist_ok=True)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(output, selection, totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    args = parser.parse_args()
    frozen = _panel(args.lab)
    for path in args.checkpoints:
        _evaluate(args.lab, path.resolve(), *frozen)
