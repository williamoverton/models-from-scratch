"""Stream full answered chats from the local training shards, before tokenization."""

import json
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import pyarrow.parquet as pq
from conversation_pack import SOURCES
from tool_calling.prepare_data import _sha256

HICUPID = {
    'dialogue': '7962b9cf9a21fd27ccc8eb5fb6f7160d6a7c513165653d10a2e83d75e31e51d0',
    'qa': '18827615fe53f142970dfe903aa3e6740ac61fde1fa001fd2651d57ed7a0cd26',
}


def paths(root: Path, source: str) -> list[Path]:
    """List the training shards in stable row order, never the test split."""
    if source == 'smol':
        data = root / 'assistant-rd-20261225/sources/smol-smoltalk/data'
        return [data / f'train-{i:05d}-of-00004.parquet' for i in range(4)]
    if source == 'hicupid':
        data = root / 'overnight-20261228/hicupid'
        return [data / name / 'train-00000-of-00001.parquet' for name in HICUPID]
    if source == 'simple':
        return [root / 'overnight-20261228/simple/data/train-00000-of-00001.parquet']
    if source == 'forage':
        return [root / 'overnight-20261228/forage/teacher/dialogues.jsonl']
    if source not in ('wildchat', 'oasst2'):
        raise ValueError(f'Unknown dialogue source: {source}')
    return [root / 'conversation-20261227/raw' / Path(SOURCES[source][2]).name]


def smol_labels(root):
    """Check coverage against the upstream shard labels, not a hard-coded category list."""
    return {name for path in paths(root, 'smol')
            for name in pq.read_table(path, columns=['source']).column('source').unique().to_pylist()}


def _rows(path, columns, stats):
    """Stream only the columns required to build conversations."""
    for batch in pq.ParquetFile(path).iter_batches(1024, columns=columns):
        stats['raw_rows'] += batch.num_rows
        yield from batch.to_pylist()


def _wildchat(path, stats):
    """Read English turns without retaining unrelated metadata."""
    columns = ['conversation_hash', 'language', *('conversation.list.element.' + field
               for field in ('role', 'content', 'language'))]
    for row in _rows(path, columns, stats):
        turns = row['conversation'] or []
        if row['language'] != 'English' or any(m['language'] != 'English' for m in turns):
            stats['non_english'] += 1
            continue
        for turn in turns:
            del turn['language']
        yield row['conversation_hash'], turns


def _branch(user, children):
    """Prefer the best ranked answer, then the longest answered continuation."""
    best, score = [], ()
    for answer in children.get(user['message_id'], ()):
        if answer['role'] != 'assistant':
            continue
        followups = (_branch(turn, children) for turn in children.get(answer['message_id'], ())
                     if turn['role'] == 'prompter')
        tail = max(followups, key=len, default=[])
        rank = answer['rank']
        key = (rank is None, rank, -len(tail))
        if not best or key < score:
            best = [{'role': 'user', 'content': user['text']},
                    {'role': 'assistant', 'content': answer['text']}, *tail]
            score = key
    return best


def _oasst2(path, stats):
    """Build one coherent branch per reviewed English tree."""
    fields = ['message_tree_id', 'message_id', 'parent_id', 'text', 'role', 'rank',
              'lang', 'deleted', 'synthetic', 'review_result']
    # The pinned train shard stores each tree contiguously, even across batch boundaries.
    for tree, rows in groupby(_rows(path, fields, stats), itemgetter('message_tree_id')):
        children = defaultdict(list)
        root = None
        for row in rows:
            if row['lang'] != 'en' or row['deleted'] or row['synthetic'] or not row['review_result']:
                stats['excluded_nodes'] += 1
            elif not row['text'] or not row['text'].strip():
                stats['empty_nodes'] += 1
            elif row['parent_id']:
                children[row['parent_id']].append(row)
            elif row['message_id'] == tree and row['role'] == 'prompter':
                root = row
        yield tree, _branch(root, children) if root else []


def _hicupid(shards, stats):
    """Append each preference question to its own user's complete supporting dialogue."""
    for path in shards:
        if _sha256(path) != HICUPID[path.parent.name]:
            raise ValueError(f'Unexpected HiCUPID train shard: {path}')

    # Both pinned shards are grouped by user, with turn IDs in chronological order.
    history, questions = shards
    turns = _rows(history, ['user_id', 'dialogue_id', 'user', 'assistant', 'type'], stats)
    cases = _rows(questions, ['user_id', 'dialogue_id', 'question_id', 'question', 'personalized_answer', 'type'], stats)
    user = itemgetter('user_id')
    for (uid, rows), (owner, queries) in zip(groupby(turns, user), groupby(cases, user), strict=True):
        if uid != owner:
            raise ValueError('HiCUPID user mismatch')
        conversations = defaultdict(list)
        for row in rows:
            if row['type'] == 'persona':
                conversations[row['dialogue_id']].extend(
                    {'role': role, 'content': row[role]} for role in ('user', 'assistant')
                )

        # Schedule histories claim to have used tools. Profile cases combine six histories.
        for query in queries:
            if query['type'] != 'persona':
                continue
            dialogue, = query['dialogue_id']
            messages = conversations[dialogue]
            if not messages:
                raise ValueError('Missing HiCUPID preference history')
            yield f'hicupid:{uid}:{query["question_id"]}', 'hicupid', [
                *messages, {'role': 'user', 'content': query['question']},
                {'role': 'assistant', 'content': query['personalized_answer']},
            ]


def _candidates(root, source, stats):
    """Respect earlier tree-level reservations, even if a different branch is selected."""
    shards = paths(root, source)
    if source == 'hicupid':
        yield from _hicupid(shards, stats)
        return
    if source == 'smol':
        for path in shards:
            for i, row in enumerate(_rows(path, ['source', 'messages'], stats)):
                yield f'smol:{path.stem}:{i}', row['source'], row['messages']
        return

    path, = shards
    if source == 'simple':
        if _sha256(path) != '9ab227b784e6ef79f8560efbd214aaa7c6973c9746c1ab9a58ccc0f46d9abbb7':
            raise ValueError(f'Unexpected Simple Everyday Conversations train shard: {path}')
        for i, row in enumerate(_rows(path, ['messages'], stats)):
            yield f'simple:{i}', source, row['messages']
        return
    if source == 'forage':
        with path.open('rb') as stream:
            for row in map(json.loads, stream):
                stats['raw_rows'] += 1
                yield row['id'], source, row['messages']
        return
    if _sha256(path) != SOURCES[source][3]:
        raise ValueError(f'Unexpected source: {path}')
    held = set()
    for split in ('dev', 'blind'):
        with (path.parent.parent / f'{split}.jsonl').open() as stream:
            held.update(json.loads(line)['id'] for line in stream)
    reader = _wildchat if source == 'wildchat' else _oasst2
    for group, messages in reader(path, stats):
        origin = f'{source}:{group}'
        if origin in held:
            stats['reserved_roots'] += 1
            continue
        yield origin, source, messages


def dialogues(root: Path, source: str, stats: Counter):
    """Leave system folding and trimming a final unanswered user to smol_chat."""
    for origin, category, messages in _candidates(root, source, stats):
        start = 1 if messages and messages[0]['role'] == 'system' else 0
        if not messages or len(messages) < start + 2:
            stats['no_answer'] += 1
        elif any(not m['content'] or not m['content'].strip() or
                 (i >= start and m['role'] != ('user', 'assistant')[(i - start) % 2])
                 for i, m in enumerate(messages)):
            stats['malformed'] += 1
        else:
            yield origin, category, messages
