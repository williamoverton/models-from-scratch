"""Select intact, short training conversations and article-separated QA probes.

From the workspace root, download the four parquet datasets in EXPERIMENTS_LOG.md
under $lab/sources/<dataset-name>, retaining their original directory structure.
uv run --locked python scripts/waltzer_assistant/foundation_data.py "$lab"
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
from model_tokenizer import Tokenizer
from tool_calling.framing import CONTROL_TOKENS, format_record
from tool_calling.prepare_data import _sha256


def _rows(root, name, split):
    """Read only one upstream split, without loading dataset-provided code."""
    paths = sorted((root / name).rglob(f'{split}-*.parquet'))
    if not paths:
        raise FileNotFoundError(f'No {split} parquet files for {name}')
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(2048):
            yield from batch.to_pylist()


def _conversation(source, messages):
    """Use only ordinary text; the trainer supplies the assistant boundary."""
    return {'tools': [], 'messages': messages,
            'execution': {'schema_id': source, 'task_id': source}}


def turns(source, pairs):
    """Translate a list of (question, answer) pairs into a framed conversation."""
    return _conversation(source, [{'role': role, 'content': content} for pair in pairs
                                  for role, content in zip(('user', 'assistant'), pair, strict=True)])


def _verified(question, answer, constraints):
    """Check the named surface requirement, not correctness of the prose itself."""
    if constraints == ['punctuation:use no comma']:
        return ',' not in answer and 'comma' in question.lower()
    if constraints == ['in english and capital']:
        return answer.isupper() and 'capital' in question.lower()
    if constraints == ['format:use json format']:
        try:
            return isinstance(json.loads(answer), (dict, list))
        except json.JSONDecodeError:
            return False
    if constraints is not None:
        return False
    # Keep useful requests rather than instructions demonstrating a format with filler.
    match = re.search(r'(exactly|at least) ([2-6]) bullet points?', question, re.IGNORECASE)
    if not match or match.start() < 25 or 'point one' in answer.lower():
        return False
    lines = [line for line in answer.splitlines() if line.strip()]
    if not all(line.startswith(('* ', '- ')) for line in lines):
        return False
    count = int(match[2])
    if len(lines) < count or (match[1].lower() == 'exactly' and len(lines) != count):
        return False
    limit = re.search(r'(?:less than|no more than) (\d+) words', question, re.IGNORECASE)
    if limit and len(answer.split()) >= int(limit[1]):
        return False
    return not re.search(r'postscript|P\.S\.|lowercase|uppercase|keyword|sentence|finish|placeholder|title', question, re.IGNORECASE)


def _chats(root, rng):
    """Keep one complete prefix per short conversation; never truncate an answer."""
    sources = {'smol-magpie-ultra-short', 'openhermes-50k', 'everyday-conversations'}
    seen = set()
    for name in ('smol-smoltalk', 'tulu-3-sft-personas-instruction-following'):
        for row in _rows(root, name, 'train'):
            source = row.get('source', 'tulu')
            if source not in sources | {'smol-contraints', 'tulu'}:
                continue
            messages = row['messages']
            ends = []
            size = 0
            for i, msg in enumerate(messages[:6]):
                text = msg['content'].strip()
                size += len(text)
                if (msg['role'] != ('user', 'assistant')[i % 2] or not text or size > 1350
                        or any(marker in text for marker in CONTROL_TOKENS)):
                    break
                if i % 2 and 1 <= len(text) <= 560:
                    ends.append(i + 1)
            if not ends:
                continue
            question = messages[0]['content'].strip()
            if '```' in question or 'as an ai' in question.lower():
                continue
            if source in sources:
                # Most Everyday Conversations start with the same few greetings.
                # Prefer an intact follow-up when it fits the short training window.
                stop = rng.choice([n for n in ends if n > 2] or ends)
                pool = 'chat' if stop == 2 else 'dialogue'
            else:
                if 2 not in ends or not _verified(question, messages[1]['content'].strip(), row.get('constraints')):
                    continue
                pool, stop = 'format', 2
            questions = tuple(msg['content'].strip() for msg in messages[:stop:2])
            if questions in seen:
                continue
            seen.add(questions)
            cleaned = [{'role': x['role'], 'content': x['content'].strip()} for x in messages[:stop]]
            yield pool, _conversation(source, cleaned)


def _qa(root, name, split, rng):
    """Partition upstream validation by article or passage, not by individual questions."""
    for row in _rows(root, name, split):
        question = row['question'].strip()
        if name == 'squad_v2':
            partition = row['title']
            evidence = row['context']
            answers = row['answers']['text']
            if answers and (len(answers[0]) > 70 or answers[0] not in evidence):
                continue
            target = answers[0] if answers else 'UNKNOWN'
            pool = 'span' if answers else 'missing'
            instruction = rng.choice(('Give just the answer from the passage, or UNKNOWN if it is missing.',
                                      'Copy the shortest answer from the text. If not stated, reply UNKNOWN.'))
        else:
            partition = evidence = row['passage']
            target = 'YES' if row['answer'] else 'NO'
            pool = 'yes' if row['answer'] else 'no'
            question = question.rstrip('?') + '?'
            answers = [target]
            instruction = rng.choice(('Reply only YES or NO.', 'Write YES or NO.', 'Answer NO or YES only.'))
        if len(evidence) > 1220:
            continue
        part = split
        if part == 'validation' and sha256(partition.encode()).digest()[0] % 2:
            part = 'confirmation'
        prompt = f'{evidence}\n{question}\n{instruction}'
        case = turns(pool, [(prompt, target)])
        case['execution'].update(references=answers or [target], source_id=row.get('id', question))
        yield part, pool, case


def prepare(lab):
    """Bind local selections to source file digests and log the exact length filters."""
    root = lab / 'sources'
    dest = lab / 'pool'
    dest.mkdir()
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    rng = Random(20261225)
    pools = defaultdict(list)
    for pool, case in _chats(root, rng):
        pools['train', pool].append(case)
    for name in ('boolq', 'squad_v2'):
        for split in ('train', 'validation'):
            for part, pool, case in _qa(root, name, split, rng):
                pools[part, pool].append(case)
    limits = {'chat': 24000, 'dialogue': 12000, 'format': 6000,
              'yes': 5000, 'no': 5000, 'span': 15000, 'missing': 15000}
    manifest = {'sources': {str(p.relative_to(root)): _sha256(p) for p in sorted(root.rglob('*.parquet'))},
                'tokenizer': _sha256(lab / 'base/tokenizer.json'), 'pools': {}}
    for (part, pool), rows in sorted(pools.items()):
        path = dest / f'{part}-{pool}.jsonl'
        rng.shuffle(rows)
        count = Counter()
        with path.open('x') as out:
            for case in rows:
                framed = format_record(tokenizer, case)
                if len(framed['tokens']) > 384 or sum(framed['loss_mask']) > 180:
                    continue
                count[case['execution']['schema_id']] += 1
                print(json.dumps(case, ensure_ascii=False), file=out)
                if count.total() == (limits[pool] if part == 'train' else 256):
                    break
        manifest['pools'][path.name] = {'sha256': _sha256(path), 'counts': count}
        print(path.name, dict(count), flush=True)
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
