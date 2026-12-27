"""Freeze original v3 workflows, native mentor prompts and rehearsal without a GPU."""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from unicodedata import normalize

from cf_plan import _check_replay, _key, completion, prefix
from distill_lfm import LFM3
from model_tokenizer import Tokenizer
from posttrain import _state
from tool_calling.prepare_data import _sha256
from tool_calling.turn import Turn
from tool_rl_episode import Episode, decisions
from tool_rl_teacher import mentor_prompt, teacher_spec


def candidates(bundle, split, source, count, rng):
    """Hash every byte, but parse only one random row per interval of the ordered file."""
    total = source['records']
    stride = max(1, total // max(8192, 10 * count))
    pick = rng.randrange(min(total, stride))
    digest = sha256()
    groups = {False: defaultdict(list), True: defaultdict(list)}
    seen = 0
    with (bundle / 'structured' / f'{split}.jsonl').open('rb') as stream:
        for seen, raw in enumerate(stream, 1):
            digest.update(raw)
            if seen - 1 != pick:
                continue
            start = (pick // stride + 1) * stride
            pick = rng.randrange(start, min(total, start + stride)) if start < total else -1
            row = json.loads(raw)
            messages = row['messages']
            calls = sum('tool_call' in msg for msg in messages)
            if not calls:
                continue  # v3 can also carry plain Q&A
            meta = row['execution']
            users = sum(msg['role'] == 'user' for msg in messages)
            key = meta['schema_id'], meta['task_id'], calls, users
            # Retain bytes, not a Python object graph for every candidate.
            groups[calls > 1][key].append((seen, raw))
    if seen != total or digest.hexdigest() != source['structured_sha256']:
        raise ValueError(f'{split}: structured count or SHA-256 differs from v3 manifest')
    return groups


def balanced(groups, rng):
    """Cycle shuffled task/trace strata before taking another presentation."""
    active = list(groups)
    for bucket in groups.values():
        rng.shuffle(bucket)
    while active:
        rng.shuffle(active)
        for key in active:
            yield key, groups[key].pop()
        active = [key for key in active if groups[key]]


def requests(row):
    """Compare normalized user requests across splits, independent of tools and answers."""
    return {' '.join(normalize('NFKC', msg['content']).casefold().split())
            for msg in row['messages'] if msg['role'] == 'user'}


def checked_length(tokenizer, row, context):
    """Require strict host/assistant alternation and lossless spaced runtime decoding."""
    path = Episode(row)
    expected = 'user'
    longest = 0
    for msg in row['messages']:
        if msg['role'] != expected:
            return None
        if expected == 'assistant':
            prompt = path.prompt(tokenizer)
            output = completion(tokenizer, msg)
            longest = max(longest, len(prompt) + len(output) - 1)
            if longest > context:
                return None
            turn = Turn(tokenizer, row['tools'], spaced=True)
            for token in output:
                if turn.response is not None:
                    raise ValueError(f"{row['id']}: tokens after stop")
                turn.accept(token)
            path.advance(prompt, turn)
            if turn.response != msg or path.failure:
                raise ValueError(f"{row['id']}: failed spaced Turn round trip")
            expected = 'tool' if 'tool_call' in msg else 'user'
        else:
            if set(msg) != {'role', 'content'} or not isinstance(msg['content'], str):
                return None
            expected = 'assistant'
    return longest if expected == 'user' and path.complete else None


def routing(row):
    """Flag when copying words from the request cannot uniquely pick the first operation."""
    if 'tool_call' not in row['messages'][1]:
        return 'clarify'
    if len(row['tools']) == 1:
        return 'alone'
    target = row['messages'][1]['tool_call']['name']
    words = set(re.findall('[a-z]{4,}', row['messages'][0]['content'].lower()))
    scores = {t['name']: len(words.intersection(re.findall('[a-z]{4,}', t['description'].lower())))
              for t in row['tools']}
    best = scores.pop(target)
    return 'unique' if best > max(scores.values()) else 'tie_or_loss'


def select(groups, split, count, rng, tokenizer, context, excluded=()):
    """Alternate single and chained requests, without reusing a request or a held-out schema."""
    forbidden = {row['schema'] for row in excluded}
    blocked = {text for row in excluded for text in requests(row)}
    streams = {multi: balanced(buckets, rng) for multi, buckets in groups.items()}
    rows: list[dict] = []
    unique = set()
    lengths = []
    while len(rows) < count:
        if not streams:
            raise ValueError(f'{split}: only {len(rows)} distinct eligible candidates for {count} rows')
        order = list(streams)
        rng.shuffle(order)
        for multi in order:
            for (schema, task, _, _), (line, raw) in streams[multi]:
                if schema in forbidden:
                    continue
                source = json.loads(raw)
                row = {'id': f'{split}:{line}', 'schema': schema, 'task': task,
                       'tools': source['tools'], 'messages': source['messages']}
                texts = requests(row)
                if blocked.intersection(texts) or not texts.isdisjoint(unique):
                    continue
                length = checked_length(tokenizer, row, context)
                if length is None:
                    continue
                row['cue'] = routing(row)
                unique.update(texts)
                rows.append(row)
                lengths.append(length)
                break
            else:
                del streams[multi]
            if len(rows) == count:
                break
    lengths.sort()
    summary = {
        'schemas': len({r['schema'] for r in rows}),
        'tasks': len({(r['schema'], r['task']) for r in rows}),
        'calls': Counter(sum('tool_call' in m for m in r['messages']) for r in rows),
        'users': Counter(sum(m['role'] == 'user' for m in r['messages']) for r in rows),
        'tools': Counter(len(r['tools']) for r in rows),
        'routing_cue': Counter(r['cue'] for r in rows),
        'tokens': {'min': lengths[0], 'median': lengths[count // 2], 'max': lengths[-1]},
    }
    return rows, summary


def mentors(train, count, rng, teacher):
    """Interleave two continuations, two stops and one user decision per five steps."""
    pools = {'continue': [], 'stop': [], 'user': []}
    for row in train:
        for i, msg in enumerate(row['messages']):
            if msg['role'] != 'assistant':
                continue
            kind = 'continue' if 'tool_call' in msg else 'stop'
            if row['messages'][i - 1]['role'] == 'user':
                kind = 'user'
            pools[kind].append((row, i))
    for pool in pools.values():
        rng.shuffle(pool)
    rows = []
    decisions = Counter()
    while len(rows) < count:
        block = ['continue', 'stop', 'continue', 'stop', 'user']
        rng.shuffle(block)
        if not any(pools.values()):
            raise ValueError('More mentor steps requested than selected training decisions')
        for kind in block:
            if not pools[kind]:
                continue
            row, i = pools[kind].pop()
            example = {'id': f"{row['id']}:{i}", 'tools': row['tools'],
                       'messages': row['messages'][:i], 'target': row['messages'][i]}
            example['lfm_prompt'] = mentor_prompt(teacher, example)
            rows.append(example)
            decisions[kind] += 1
            if len(rows) == count:
                break
    lengths = [len(row['lfm_prompt']) for row in rows]
    return rows, {'decisions': decisions, 'teacher': teacher_spec(),
                  'prompt_tokens': sum(lengths), 'longest_prompt': max(lengths)}


def rehearsal(lab, tokenizer, held, count, rng):
    """Balance old reading, missing tools, arithmetic/logic, and conversation training rows."""
    pools = defaultdict(list)
    sources = {}
    groups = {
        'release-fields-20261227': {'coqa-open': 'reading', 'coqa-next': 'reading',
                                    'not-offered': 'absent', 'follow-direct': 'dialogue',
                                    'follow-with-hello': 'dialogue'},
        'route-shuffle': {'logic': 'logic', 'prior_digits': 'logic', 'prior_quantity': 'logic',
                          'prior_equation': 'logic', 'prior_school_plain': 'logic'},
    }
    for name, families in groups.items():
        path = lab / f'{name}.jsonl'
        info = json.loads(path.with_suffix('.json').read_bytes())
        if _sha256(path) != info['sha256'] or _sha256(lab / 'base/tokenizer.json') != info['tokenizer']:
            raise ValueError(f'Changed replay source: {name}')
        sources[name] = info['sha256']
        with path.open('rb') as stream:
            for family, batch in map(json.loads, stream):
                if family in families:
                    pools[families[family]].extend(batch)
    if set(pools) != {'reading', 'absent', 'dialogue', 'logic'}:
        raise ValueError('Missing a required rehearsal family')
    rows = []
    for pool in pools.values():
        rng.shuffle(pool)
    while len(rows) < count:
        order = list(pools)
        rng.shuffle(order)
        for group in order[:count - len(rows)]:
            if not pools[group]:
                raise ValueError(f'Not enough {group} training records to rehearse')
            rows.append({'family': group, **pools[group].pop()})
    _check_replay(tokenizer, rows, held, tokenizer.vocab_size)
    return rows, {'sources': sources, 'groups': Counter(r['family'] for r in rows)}


def save(course, split, rows, summary):
    """Write a content-addressed split without overwriting an earlier course."""
    digest = sha256()
    with (course / f'{split}.jsonl').open('xb') as stream:
        for row in rows:
            raw = (json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
            stream.write(raw)
            digest.update(raw)
    return {'sha256': digest.hexdigest(), 'rows': len(rows), **summary}


def prepare(args):
    """Bind all training inputs to one full optimizer checkpoint and two disjoint dev panels."""
    if args.course.exists():
        raise FileExistsError(args.course)
    if min(args.rows, args.validation_rows, args.chain_rows, args.mentors) < 1:
        raise ValueError('All split sizes must be positive')
    if not args.parent.match('step-*.pt'):
        raise ValueError('Choose a frozen step-N.pt assistant checkpoint')
    lab = args.parent.parents[1]
    raw = (args.bundle / 'manifest.json').read_bytes()
    source = json.loads(raw)
    if source['format'] != 'tool-calling-data' or source['version'] != 3:
        raise ValueError('Expected tool-calling-data v3')
    origin = json.loads((lab / 'origin.json').read_bytes())
    tokens = lab / 'base/tokenizer.json'
    config = lab / 'base/config.json'
    state = _state(args.parent)
    if (state['identity']['base'] != origin['new']['base']
            or state['identity']['tokenizer'] != origin['new']['tokenizer']
            or _sha256(lab / 'base/model.safetensors') != origin['new']['base']
            or not state['optimizer']['state'] or not {'cuda_random', 'scaler'} <= state.keys()):
        raise ValueError('Expected a complete THINK assistant checkpoint with optimizer state')
    parent = {'sha256': _sha256(args.parent), 'total': state['total'], 'base': origin['new']['base']}
    del state
    if (source['tokenizer_sha256'] != origin['identity']['tokenizer']
            or _sha256(tokens) != origin['new']['tokenizer']
            or _sha256(config) != origin['new']['config_sha256']):
        raise ValueError('Expected the original bundle tokenizer and frozen THINK lab')
    tokenizer = Tokenizer.load(tokens)
    context = json.loads(config.read_bytes())['model_settings']['context_length']
    rng = Random(args.seed)
    splits = source['splits']
    teacher = LFM3()  # Authenticate the local snapshot and use its native tokenizer only.
    print('Checking structured v3 source and selecting disjoint workflows ...', flush=True)
    groups = candidates(args.bundle, 'train', splits['train'], args.rows, rng)
    # The original validation split contains single calls. Reserve whole multi-call schemas
    # before sampling training; an older ancestor may already have seen those schemas.
    available = sorted({key[0] for key in groups[True]})
    reserve = set(rng.sample(available, min(24, len(available))))
    challenge = {True: {k: v for k, v in groups[True].items() if k[0] in reserve}}
    chains, chained = select(challenge, 'train', args.chain_rows, rng, tokenizer, context)
    for multi, buckets in groups.items():
        groups[multi] = {k: v for k, v in buckets.items() if k[0] not in reserve}
    train, training = select(groups, 'train', args.rows, rng, tokenizer, context, chains)
    del groups, challenge
    dev, validation = select(candidates(args.bundle, 'validation', splits['validation'], args.validation_rows, rng),
                             'validation', args.validation_rows, rng, tokenizer, context, train + chains)
    held = {_key(prefix(tokenizer, {'tools': menu, 'messages': row['messages'][:i]}))
            for row in dev + chains for i in decisions(row) for menu in (row['tools'], row['tools'][::-1])}
    replay, practice = rehearsal(lab, tokenizer, held, args.mentors, rng)
    print('Rendering native teacher requests without generating answers ...', flush=True)
    lessons, teaching = mentors(train, args.mentors, rng, teacher)
    args.course.mkdir(mode=0o700, parents=True)
    manifest = {
        'format': 'waltzer-tool-rl-1', 'seed': args.seed, 'tokenizer': origin['new']['tokenizer'],
        'parent': parent, 'context_length': context, 'source_manifest_sha256': sha256(raw).hexdigest(),
        'source': {name: {'sha256': splits[name]['structured_sha256'], 'rows': splits[name]['records']}
                   for name in ('train', 'validation')},
        'splits': {'train': save(args.course, 'train', train, training),
                   'validation': save(args.course, 'validation', dev, validation),
                   'chains': save(args.course, 'chains', chains, chained),
                   'replay': save(args.course, 'replay', replay, practice),
                   'mentor': save(args.course, 'mentor', lessons, teaching)},
    }
    text = json.dumps(manifest, indent=2)
    (args.course / 'manifest.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('course', type=Path)
    parser.add_argument('--rows', type=int, default=16384)
    parser.add_argument('--validation-rows', type=int, default=384)
    parser.add_argument('--chain-rows', type=int, default=128)
    parser.add_argument('--mentors', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=271927)
    prepare(parser.parse_args())
