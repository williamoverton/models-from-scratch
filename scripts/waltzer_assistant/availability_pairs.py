"""Training-only first decisions with and without a matching declaration. Never dispatch an action."""

import ast
import json
import re
from collections import Counter
from random import Random

from binding_plan import _first_action
from external_transfer import menus
from lesson_plan import BUNDLE, encode
from tool_calling.prepare_data import _sha256

_GLAIVE = 'e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad'
_ACE = 'ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e'
_READ = re.compile(r'^(?:get|read|find|lookup|search|fetch|list|estimate|calculate|compute|convert|check)(?!out)',
                   re.IGNORECASE)
_EVERYDAY = re.compile(r'\b(?:recipes?|bookstores?|books?|hotels?|trains?|weather|flights?|movie[s]?|fare|tips?|'
                       r'discount[s]?|restaurants?|news|ingredients?|events?|journey|city|cities|sports?|concerts?|'
                       r'travel|tickets?|vacation|stores?|local|museums?|distance|temperature|delivery|postage|'
                       r'hikes?|library|tour|shop|fruits?|parcel|town|bus|plane|holidays?|schedules?)\b', re.IGNORECASE)
_FILTER = re.compile(r'password|payment|account|auth|secret|credential|email|credit|loan|patient|bank|coin|health|'
                     r'login|biolog|vaccine|medicine|disease|insurance|stock|phone|prescri|token|user.id|'
                     r'api.key|private|://|\b(?:ip|ID|DNA)\b|@', re.IGNORECASE)
_GLAIVE_CALL = re.compile(r'''\{"name":\s*"([a-zA-Z_]\w*)",\s*"arguments":\s*'(\{.*\})'\}''')
_UNAVAILABLE = ("I don't have a tool for that.", "I can't do that with the available tools.",
                "None of these tools can do that.", "I don't have the right tool for that request.")


def _glaive(row):
    """Read the initial call's quoted JSON arguments and the matching JSON declaration."""
    first = row['chat'].partition('<|endoftext|>')[0]
    prompt, _, text = first.partition('ASSISTANT: <functioncall> ')
    match = _GLAIVE_CALL.fullmatch(text.strip())
    if match is None:
        return None
    name, arguments = match.groups()
    declarations = row['system'].partition('\n')[-1].strip()
    while declarations:
        tool, length = json.JSONDecoder().raw_decode(declarations)
        if tool['name'] == name:
            return prompt.removeprefix('USER:').strip(), tool, json.loads(arguments)
        declarations = declarations[length:].lstrip()
    return None


def _toolace(row):
    """Inspect only a single keyword-only call with scalar literals. Do not evaluate the source."""
    first, second = row['conversations'][:2]
    header, sep, text = row['system'].partition('invoke:\n[')
    response = second['value']
    if not sep or not header or len(response) > 512 or not re.fullmatch(r'\[[a-zA-Z_]\w*\(.*\)\]', response):
        return None
    call = ast.parse(response[1:-1], mode='eval').body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
        return None
    if any(not k.arg or not isinstance(k.value, ast.Constant) for k in call.keywords):
        return None
    tools, _ = json.JSONDecoder().raw_decode('[' + text)
    args = {k.arg: k.value.value for k in call.keywords}
    matches = [t for t in tools if t['name'] == call.func.id]
    if len(matches) != 1 or len(args) != len(call.keywords):
        return None
    return first['value'].strip(), matches[0], args


def _ordinary(prompt, tool, args):
    """Admit short consumer lookups with distinct arguments that actually occur in the request."""
    name, desc = tool['name'], tool['description']
    if not _READ.match(name) or not _EVERYDAY.search(desc) or _FILTER.search(prompt + ' ' + desc + ' ' + name):
        return None
    if not 9 <= len(desc) <= 175 or not 8 <= len(prompt) <= 230 or not isinstance(args, dict):
        return None
    keys = list(tool['parameters'].get('properties', {}))
    if not 1 <= len(keys) <= 3 or set(keys) != set(args) or any(type(v) not in (str, int, float) for v in args.values()):
        return None
    values = [str(args[k]) for k in keys]
    if len(set(values)) != len(values) or any(not v.strip() or len(v) > 36 or prompt.count(v) != 1 for v in values):
        return None
    return prompt, {'name': name, 'parameters': keys, 'description': desc}, values


def public_requests(lab):
    """Reserve evaluation names, descriptions and requests. No upstream tool results enter training."""
    names, prompts, descriptions = set(), set(), set()
    with (BUNDLE / 'structured/validation.jsonl').open() as stream:
        for record in map(json.loads, stream):
            names.update(t['name'].casefold() for t in record['tools'])
            descriptions.update(t['description'].casefold() for t in record['tools'])
            prompts.add(record['messages'][0]['content'].strip().casefold())
    for case, _ in menus(lab):
        names.add(case['messages'][1]['tool_call']['name'].casefold())
        descriptions.update(t['description'].casefold() for t in case['tools'])
        prompts.add(case['messages'][0]['content'].strip().casefold())
    sources = [('glaive/glaive-function-calling-v2.json', _GLAIVE, _glaive), ('toolace/data.json', _ACE, _toolace)]
    stats, counts = Counter(), Counter()
    rng = Random(229)
    for source, digest, parse in sources:
        path = lab / 'external' / source
        if _sha256(path) != digest:
            raise ValueError(f'Unexpected training source: {path}')
        rows = json.loads(path.read_bytes())
        rng.shuffle(rows)
        for row in rows:
            try:
                request = parse(row)
            except (SyntaxError, json.JSONDecodeError):
                stats['unparseable'] += 1
                continue
            if not request or not (request := _ordinary(*request)):
                continue
            q, tool, _ = request
            key = tool['name'].casefold()
            if key in names or tool['description'].casefold() in descriptions or q.casefold() in prompts:
                continue
            if counts[key] >= 24:
                continue
            counts[key] += 1
            prompts.add(q.casefold())
            stats[source] += 1
            yield request
    print('Public requests', stats, 'unique names', len(counts), flush=True)


def single_requests(tokenizer, rows):
    """Reconstruct simple v3 requests and their ordered data, not later tool responses."""
    ids = tokenizer.control_token_ids
    for row in rows:
        if row['tokens'].count(ids['<TOOL_CALL>']) != 1:
            continue
        action = _first_action(row, ids)
        if action is None:
            continue
        (_, keys, description), _, question, name, args = action
        tool = {'name': tokenizer.decode(name), 'description': tokenizer.decode(description[1:-1]),
                'parameters': [tokenizer.decode(key) for key in keys]}
        yield tokenizer.decode(question[1:-1]), tool, [tokenizer.decode(a) for a in args]


def _terms(item):
    """Keep unrelated alternatives apart by filtering meaningful shared words."""
    text = item[0] + ' ' + item[1]['description'] + ' ' + item[1]['name']
    return set(re.findall('[a-z]{4,}', text.lower())) - {
        'what', 'does', 'this', 'could', 'would', 'should', 'please', 'have', 'from', 'that', 'with', 'available',
        'find', 'look', 'help', 'need', 'given', 'specific', 'sample', 'calculate', 'want', 'list', 'using', 'show',
        'check', 'provide', 'then', 'give', 'current', 'your', 'tell', 'return', 'information', 'about', 'based',
    }


def contrasts(tokenizer, pool, seed):
    """For each of three requests change one offered function, preserving wording and catalog size."""
    rng = Random(seed)
    labels = [_terms(x) for x in pool]
    while True:
        order = list(range(len(pool)))
        rng.shuffle(order)
        for i in order:
            indices, used = [i], labels[i].copy()
            for j in rng.sample(order, min(len(order), 80)):
                if not used.isdisjoint(labels[j]) or any(pool[t][1]['name'] == pool[j][1]['name'] for t in indices):
                    continue
                indices.append(j)
                used.update(labels[j])
                if len(indices) == 4:
                    break
            if len(indices) != 4:
                continue
            jobs = [pool[j] for j in indices]
            tools = [tool for _, tool, _ in jobs]
            batch = []
            for prompt, target, args in jobs[:3]:
                candidates = tools[:-1].copy()
                rng.shuffle(candidates)
                # Some requests could be solved by hand. Make the lookup requirement explicit.
                if rng.randrange(3) == 0 or re.search('calculat|convert|comput', target['name'], re.IGNORECASE):
                    prompt = rng.choice(('Use a tool for this: ', 'Can you use a tool? ', 'Please use a tool. ')) + prompt
                user = {'role': 'user', 'content': prompt}
                call = {'name': target['name'], 'arguments': args}
                row = encode(tokenizer, {'tools': candidates, 'messages': [user, {'role': 'assistant', 'tool_call': call}]})
                # EXECUTE is followed by a result at runtime, not a generated end-of-document.
                row['tokens'].pop()
                row['loss_mask'].pop()
                batch.append(row)
                absent = [tools[-1] if t is target else t for t in candidates]
                reply = {'role': 'assistant', 'content': rng.choice(_UNAVAILABLE)}
                batch.append(encode(tokenizer, {'tools': absent, 'messages': [user, reply]}))
            rng.shuffle(batch)
            yield batch
