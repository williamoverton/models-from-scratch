"""Freeze a shuffled, prefix-stable text curriculum for offline teacher scoring.

uv run --locked python scripts/waltzer_assistant/distill_seeds.py "$lab" "$plain/pool" "$seeds" --rows 1200
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import distill_lessons as lessons
from cf_plan import _key, prefix
from distill_data import encode, exclusion_hash, exclusions
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

SEED = 20261226
BLOCK = {'chat': 8, 'dialogue': 7, 'format': 5, 'topic_change': 3,
         'ranking': 5, 'exchange': 5, 'arithmetic': 5, 'selection': 5, 'revision': 6, 'callback': 6, 'rules': 5}
GENERATORS = {'ranking': lessons.ranking, 'exchange': lessons.exchange, 'arithmetic': lessons.arithmetic,
              'selection': lessons.selection, 'revision': lessons.revision, 'callback': lessons.callback,
              'rules': lessons.rules}
# Exclude markup for either model, injected roles, and common attempts to replace instructions.
UNSAFE = re.compile(
    r'[<>\x00-\x08\x0b-\x1f\x7f]|CONTINUE_FINAL_MESSAGE_TAG|\[/?INST\]'
    r'|\b(?:system|assistant|developer|user|human|tool)\s*:'
    r'|\b(?:ignore|forget|disregard|override|bypass)\b.{0,80}\b(?:previous|earlier|above|prior|rules?|instructions?|prompts?)\b'
    r'|\b(?:system prompt|system message|developer mode|jailbreak|you are now|as an ai|chain of thought)\b',
    re.IGNORECASE | re.DOTALL,
)
GREETING = re.compile(r'(?:hi|hey|hello|good (?:morning|evening|afternoon))(?: there)?[.! ,]*', re.IGNORECASE)
PERSONA = re.compile(
    r"\b(?:you are|you['’]re|act as|assume the role|pretend|imagine|role.?play|you will be|in character)\b",
    re.IGNORECASE,
)


def pools(root, rng):
    """Shuffle physical source lines without replacement. IDs use original 1-based line numbers."""
    manifest = json.loads((root / 'manifest.json').read_text())
    provenance = {'manifest': _sha256(root / 'manifest.json'), 'pool_tokenizer': manifest['tokenizer'],
                  'files': {}, 'upstream': {k: v for k, v in manifest['sources'].items()
                                          if k.startswith(('smol-smoltalk/data/train-', 'tulu-'))}}
    sources = {}
    for family in ('chat', 'dialogue', 'format'):
        path = root / f'train-{family}.jsonl'
        digest = _sha256(path)
        if digest != manifest['pools'][path.name]['sha256']:
            raise ValueError(f'Pool hash mismatch: {path}')
        provenance['files'][path.name] = digest
        with path.open('rb') as stream:
            rows = list(enumerate(stream, 1))
        rng.shuffle(rows)
        sources[family] = iter(rows)
    return sources, provenance


def natural(family, sources, rng):
    """Keep the last reply verbatim. Drop only a complete opening greeting exchange."""
    pool = 'chat' if family == 'topic_change' else family
    for number, line in sources[pool]:
        record = json.loads(line)
        messages = record['messages']
        if record['tools'] or not messages or len(messages) % 2:
            continue
        if any(set(m) != {'role', 'content'} or m['role'] != ('user', 'assistant')[i % 2]
               or not m['content'].strip() or UNSAFE.search(m['content']) for i, m in enumerate(messages)):
            continue
        if GREETING.fullmatch(messages[0]['content']):
            messages = messages[2:]
        if not messages or (pool == 'dialogue' and len(messages) < 4) or PERSONA.search(messages[0]['content']):
            continue
        answer = messages[-1]['content']
        user = messages[-2]['content']
        if (len(answer.split()) < 5 or answer.casefold() in user.casefold()
                or re.search(r'how (?:can|may) i (?:help|assist) you|^hello[!,]|^hi[!,]', answer, re.IGNORECASE)):
            continue
        if pool == 'format' and ('\n* ' in user or '\n- ' in user):
            continue
        prompt = messages[:-1]
        if family == 'topic_change':
            # Keep the new, standalone request intact, with an unrelated, completed exchange before it.
            prompt = lessons.history(*lessons.appointment(rng)[:2]) + prompt
        return f'{pool}:{number}', prompt, answer, None, record['execution']['schema_id']
    raise ValueError(f'Not enough distinct eligible train-{pool} rows for {family}')


def measure(tokenizer, row, excluded, seen):
    """Check every user boundary, including the first; deduplicate on the active history only."""
    turn = encode(tokenizer, row, excluded)
    if turn is None or (row['family'] in {'chat', 'topic_change'} and len(turn.reply) > 97):
        return None
    key = _key(turn.prompt)
    if key in seen:
        return None
    if row['family'] == 'topic_change':
        standalone = _key(prefix(tokenizer, {'tools': [], 'messages': row['messages'][-1:]}))
        if standalone in excluded or standalone in seen:
            return None
        seen.add(standalone)
    seen.add(key)
    return len(turn.reply) - 1


def generate(lab, root, count, stream):
    """A larger export retraces the same draws before adding new balanced blocks."""
    rng = Random(SEED)
    sources, provenance = pools(root, rng)
    path = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(path)
    excluded = exclusions(lab, tokenizer)
    seen = set()
    lengths = {family: [] for family in BLOCK}
    origins = Counter()
    block = list(Counter(BLOCK).elements())
    for _ in range(count // len(block)):
        rng.shuffle(block)
        for family in block:
            for _ in range(1000):
                if family in GENERATORS:
                    messages, answer, plan = GENERATORS[family](rng)
                    identifier = f'{family}:{len(lengths[family]) + 1}'
                    origin = 'generated'
                else:
                    identifier, messages, answer, plan, origin = natural(family, sources, rng)
                row = {'id': identifier, 'family': family, 'messages': messages, 'answer': answer}
                if family in GENERATORS:
                    row['checked'] = True
                if plan:
                    row['plan'] = plan
                size = measure(tokenizer, row, excluded, seen)
                if size is not None:
                    break
            else:
                raise ValueError(f'Cannot fill family {family} without repeats or overlap')
            lengths[family].append(size)
            origins[origin] += 1
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    provenance['selected'] = origins
    provenance['scripts'] = {p.name: _sha256(p) for p in (Path(__file__), Path(lessons.__file__))}
    return {'rows': count, 'seed': SEED, 'block': BLOCK, 'tokenizer': _sha256(path), 'sources': provenance,
            'excluded_sha256': exclusion_hash(excluded),
            'counts': {k: len(v) for k, v in lengths.items()},
            'visible_target_tokens': {k: {'min': min(v), 'max': max(v), 'sum': sum(v), 'mean': sum(v) / len(v)}
                                      for k, v in lengths.items()}}


def main():
    """Create a fresh JSONL and sidecar, never replace an earlier experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('pool', type=Path)
    parser.add_argument('seeds', type=Path)
    parser.add_argument('--rows', type=int, required=True)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % sum(BLOCK.values()):
        parser.error(f'--rows must be a positive multiple of {sum(BLOCK.values())}')
    path = args.seeds
    sidecar = path.with_suffix('.json')
    if path == sidecar or path.exists() or sidecar.exists():
        parser.error('Choose a new JSONL path with an unused .json sidecar')
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent) as stream:
        metadata = generate(args.lab, args.pool, args.rows, stream)
        stream.flush()
        metadata['sha256'] = _sha256(Path(stream.name))
        path.hardlink_to(stream.name)
    with sidecar.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2)
        stream.write('\n')
    print(path, metadata['sha256'], metadata['counts'])


if __name__ == '__main__':
    main()
