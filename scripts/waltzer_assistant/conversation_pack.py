"""Freeze real user requests and their intact public history, without any target.

.venv/bin/python scripts/waltzer_assistant/conversation_pack.py "$lab" "$root"

Place the two pinned train shards in root/raw, and pass the previous live run
with --live for its local Dolly copy and held-out OpenAssistant panel.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
from cf_plan import _key, prefix
from distill_data import exclusion_hash
from model_tokenizer import Tokenizer
from policy_pack import reserved
from tool_calling.prepare_data import _sha256

SEED = 20261227
SOURCES = {
    'wildchat': ('allenai/WildChat-1M', 'f12f35c1a0a6084770f68fa40a6167d36b1984e1',
                 'data/train-00000-of-00014.parquet', '26f20268b34238aa38fe898eed618232c1f6be52371ea398e1bbd983f15c1882'),
    'oasst2': ('OpenAssistant/oasst2', '179dd21fc55192153d94adb0e0ce8f69e222bf75',
               'data/train-00000-of-00001-88ba0162028a73fc.parquet', '9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1'),
    'dolly': ('databricks/databricks-dolly-15k', 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
              'databricks-dolly-15k.jsonl', '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'),
}
JUNK = re.compile(
    r'\b(role[ -]?play(?:ing)?|jailbreak|nsfw|erotica?|porn\w*|aiprm|seo[- ]optimized|'
    r'ignore (?:all )?previous instructions|do anything now|you are now|in character)\b|'
    r'(.)\2{15}|\b(\w+)(?:\s+\3){6,}\b', re.IGNORECASE,
)


def wildchat(path, rng, counts):
    """Choose one actual request per conversation, discarding everything after it."""
    columns = ['conversation_hash', 'language', *('conversation.list.element.' + field
               for field in ('role', 'content', 'language'))]
    for batch in pq.ParquetFile(path).iter_batches(1024, columns=columns):
        counts['rows'] += batch.num_rows
        for row in batch.to_pylist():
            if row['language'] != 'English':
                continue
            turns = row['conversation']
            users = [i for i, turn in enumerate(turns) if turn['role'] == 'user']
            if not users:
                continue
            end = rng.choice(users[1:] or users)
            history = turns[:end + 1]
            if all(m['language'] == 'English' for m in history):
                yield row['conversation_hash'], [{'role': m['role'], 'content': m['content']} for m in history]


def oasst2(path, rng, counts):
    """Trace one selected prompter node back to its root, never across branches."""
    fields = ['message_id', 'parent_id', 'message_tree_id', 'text', 'role', 'lang',
              'deleted', 'synthetic', 'review_result']
    nodes, trees = {}, defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(4096, columns=fields):
        counts['rows'] += batch.num_rows
        for row in batch.to_pylist():
            if row['lang'] != 'en' or row['deleted'] or row['synthetic'] or not row['review_result']:
                continue
            nodes[row['message_id']] = row
            if row['role'] == 'prompter' and row['parent_id']:
                trees[row['message_tree_id']].append(row['message_id'])
    for root, node in nodes.items():
        if node['parent_id']:
            continue
        key = rng.choice(trees[root]) if trees[root] and rng.randrange(3) else root
        history = []
        while key in nodes:
            turn = nodes[key]
            history.append({'role': 'user' if turn['role'] == 'prompter' else turn['role'], 'content': turn['text']})
            if key == root:
                yield root, history[::-1]
                break
            key = turn['parent_id']


def dolly(path, rng, counts):
    """Use standalone requests only; no response or passage reconstruction."""
    with path.open() as stream:
        for index, line in enumerate(stream):
            counts['rows'] += 1
            row = json.loads(line)
            if not row['context']:
                yield index, [{'role': 'user', 'content': row['instruction']}]


def normalized(text):
    """Group casing, whitespace and final punctuation variants together."""
    return ' '.join(text.casefold().split()).rstrip(' .!?')


def collect(paths, tokenizer: Tokenizer, held, panel, rng, stats):
    """Keep every user message disjoint, including roots and intermediate requests."""
    controls = re.compile('|'.join(re.escape(name) for name in tokenizer.control_token_ids) +
                          r'|<\|[^<>\n]*\|>|</?think>|CONTINUE_FINAL_MESSAGE_TAG')
    seen = {normalized(s) for row in panel for s in row['user']}
    groups = {key for row in panel for key in row['source']}
    pools = defaultdict(list)
    for source, reader in [('wildchat', wildchat), ('oasst2', oasst2), ('dolly', dolly)]:
        counts = stats[source]
        for group, messages in reader(paths[source], rng, counts):
            counts['candidates'] += 1
            if any(not m['content'] or not m['content'].strip() or controls.search(m['content'])
                   or m['role'] != ('user', 'assistant')[i % 2] for i, m in enumerate(messages)):
                counts['invalid_or_control'] += 1
                continue
            users = messages[::2]
            keys = {normalized(m['content']) for m in users}
            if group in groups or keys & seen:
                counts['duplicate_or_panel'] += 1
                continue
            if any(JUNK.search(m['content']) for m in users) or not re.search(r'[a-zA-Z]{2}', users[0]['content']):
                counts['junk'] += 1
                continue
            prompt = prefix(tokenizer, {'tools': [], 'messages': messages})
            if len(prompt) >= 8192:
                counts['overlength'] += 1
                continue
            if _key(prompt) in held or (len(users) > 1 and any(
                _key(prefix(tokenizer, {'tools': [], 'messages': [m]})) in held for m in users
            )):
                counts['reserved'] += 1
                continue
            groups.add(group)
            seen.update(keys)
            multi = len(users) > 1
            counts['followup' if multi else 'initial'] += 1
            pools[source, multi].append({'id': f'{source}:{group}', 'source': source, 'messages': messages})
        print(source, counts, flush=True)
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def prepare(lab, root, live):
    """Reserve independent evaluation blocks before dealing the training mix."""
    files = {split: root / f'{split}.jsonl' for split in ('dev', 'blind', 'train')}
    if any(file.exists() for file in [*files.values(), root / 'train.json']):
        raise ValueError('Use an unused output directory')
    paths, sources = {}, {}
    for source, (repo, revision, filename, digest) in SOURCES.items():
        path = (live / 'dolly' if source == 'dolly' else root / 'raw') / Path(filename).name
        if _sha256(path) != digest:
            raise ValueError(f'Unexpected source: {path}')
        paths[source] = path
        sources[source] = {'repo': repo, 'revision': revision, 'file': filename, 'sha256': digest}
    tokens = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(tokens)
    held = reserved(lab, tokenizer)
    panel = live / 'open-users/turns.jsonl'
    rng = Random(SEED)
    stats = defaultdict(Counter)
    pools = collect(paths, tokenizer, held, [json.loads(line) for line in panel.read_text().splitlines()], rng, stats)
    outputs = {}
    for split, path in files.items():
        followups = 6 if split == 'train' else 8
        recipe = {('wildchat', True): followups, ('wildchat', False): 16 - followups,
                  ('oasst2', True): 2, ('oasst2', False): 1, ('dolly', False): 1}
        blocks = min(len(pools[key]) // n for key, n in recipe.items())
        if split != 'train':
            if blocks < 5:
                raise ValueError('Insufficient evaluation threads')
            blocks = 5
        elif blocks < 200:
            raise ValueError('Insufficient training threads')
        counts = Counter()
        with path.open('x') as stream:
            for _ in range(blocks):
                block = [pools[key].pop() for key, n in recipe.items() for _ in range(n)]
                rng.shuffle(block)
                for item in block:
                    counts[item['source']] += 1
                    counts['followups'] += int(len(item['messages']) > 1)
                    print(json.dumps(item, ensure_ascii=False), file=stream)
        outputs[split] = {'rows': blocks * 20, 'counts': counts, 'sha256': _sha256(path)}
    metadata = {
        'seed': SEED, 'sources': sources, 'observed': stats, 'splits': outputs,
        'sha256': outputs['train']['sha256'], 'tokenizer': _sha256(tokens),
        'reserved': exclusion_hash(held), 'open_users': _sha256(panel),
    }
    (root / 'train.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--live', type=Path, default=Path('trained-models/waltzer/lfm3-live-20261226'))
    args = parser.parse_args()
    prepare(args.lab, args.root, args.live)
