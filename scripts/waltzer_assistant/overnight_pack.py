"""Pack complete training examples for the overnight THINK continuation, without loading a model.

uv run --locked python scripts/waltzer_assistant/overnight_pack.py ROOT WORK [SOURCE ...]
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import overnight_dialogues
import overnight_rehearsal
import pyarrow as pa
from conversation_pack import normalized
from model_tokenizer import Tokenizer
from open_trace_pack import MIX
from smol_chat import conversation
from tool_calling.prepare_data import ENCODED_SCHEMA, _sha256
from tool_calling.tool_base import ToolBase

LAB = 'assistant-think-20261225'
BASE_CHAT = ('smol', 'wildchat', 'oasst2')
SOURCES = (*BASE_CHAT, 'reading', 'reasoning', 'tools', 'format', 'logic')
CHAT = (*BASE_CHAT, 'hicupid', 'simple', 'forage')


def resolved(files):
    """Compare file identities independently of relative or absolute CLI paths."""
    return {Path(path).resolve(): digest for path, digest in files.items()}


def held_out(root, work):
    """Reserve test questions, not all conversations sharing a greeting or a topic."""
    study = root / 'release-study-20261227'
    files = [work / 'dev.jsonl', work / 'confirm.jsonl', study / 'sealed.jsonl',
             study / 'everyday-sealed.jsonl', root / 'smol-chat-eval-20261228/prompts.jsonl']
    files.extend(root / 'conversation-20261227' / f'{split}.jsonl' for split in ('dev', 'blind'))
    files.extend(root / 'open-traces-20261228' / f'{source}-dev.jsonl' for source in MIX)
    files.extend(study / name for name in ('reading/dev.jsonl', 'reading/confirm.jsonl',
                                            'format/dev.jsonl', 'format/check.jsonl',
                                            'menus/dev.jsonl', 'menus/confirm.jsonl'))
    reserved = set()
    for path in files:
        with path.open('rb') as stream:
            for case in map(json.loads, stream):
                questions = case.get('questions') or [m['content'] for m in case['messages'] if m['role'] == 'user']
                # A greeting alone isn't the held-out task. Protect the actual exchange.
                if len(questions) > 1 and normalized(questions[0]) in {
                    'hi', 'hey', 'hi there', 'hello', 'hello friend', 'good evening',
                }:
                    questions = questions[1:]
                reserved.update(normalized(text) for text in questions)
    return reserved, {str(path): _sha256(path) for path in files}


def _reserved_digest(held):
    """Bind the effective exclusions, not just the panel files that supplied them."""
    return sha256(json.dumps(sorted(held)).encode()).hexdigest()


def _traces(root):
    """Reuse all five full-length reasoning pools; never rebuild or read their dev rows as targets."""
    for name in MIX:
        yield root / LAB / f'open-traces-20261228-mixed-{name}.jsonl'


def _reasoning(root, digest):
    """Each previously packed decision ends in its own complete answer or call."""
    for path in _traces(root):
        info = json.loads(path.with_suffix('.json').read_bytes())
        if info['tokenizer'] != digest or info['sha256'] != _sha256(path):
            raise ValueError(f'Changed trace plan: {path}')
        with path.open('rb') as stream:
            for family, (row,) in map(json.loads, stream):
                yield family, row


def _inputs(root, source):
    """Record the exact local inputs, including split definitions for real user conversations."""
    if source == 'reasoning':
        return [p for path in _traces(root) for p in (path, path.with_suffix('.json'))]
    if source in CHAT:
        return overnight_dialogues.paths(root, source)
    return overnight_rehearsal.paths(root, source)


def _examples(root, source, tokenizer, digest, held, stats):
    """Check every user message, including prior requests that will only be seen as context."""
    if source in CHAT:
        for _, name, messages in overnight_dialogues.dialogues(root, source, stats):
            if any(normalized(m['content']) in held for m in messages if m['role'] == 'user'):
                stats['reserved'] += 1
                continue
            yield name, conversation(tokenizer, messages)
        return

    ids = tokenizer.control_token_ids
    user, assistant = ids['<USER>'], ids['<ASSISTANT>']
    rows = (_reasoning(root, digest) if source == 'reasoning'
            else overnight_rehearsal.lessons(root, tokenizer, source))
    for name, row in rows:
        tokens = row['tokens']
        start = tokens.index(user)
        while True:
            end = tokens.index(assistant, start)
            if normalized(tokenizer.decode(tokens[start + 1:end])) in held:
                stats['reserved'] += 1
                break
            try:
                start = tokens.index(user, end)
            except ValueError:
                yield name, row
                break


def pack(root, work, source):
    """Publish the native token/mask schema as a random-access Arrow file. No clipping."""
    base = ToolBase.load(root / LAB / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    ids = tokenizer.control_token_ids
    held, panels = held_out(root, work)
    path = work / f'{source}.arrow'
    receipt = path.with_suffix('.json')
    inputs = {str(f): _sha256(f) for f in _inputs(root, source)}
    if source == 'smol':
        old = root / 'assistant-rd-20261225'
        hashes = json.loads((old / 'pool/manifest.json').read_bytes())['sources']
        if any(hashes[str(Path(p).relative_to(old / 'sources'))] != h for p, h in inputs.items()):
            raise ValueError('Smol-SmolTalk training shards changed')
    identity = {'inputs': inputs, 'panels': panels, 'tokenizer': base.tokenizer_sha256,
                'reserved': _reserved_digest(held)}
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        previous = saved['identity']
        if (previous['tokenizer'] != base.tokenizer_sha256 or previous.get('reserved') != identity['reserved']
                or resolved(previous['panels']) != resolved(panels) or resolved(previous['inputs']) != resolved(inputs)
                or _sha256(path) != saved['sha256']):
            raise ValueError(f'Changed pool or inputs: {path}. Choose a new work directory.')
        print('REUSE', source, saved['stats'], flush=True)
        return
    stats, counts = Counter(), Counter()
    batch = []
    with NamedTemporaryFile(dir=work) as temporary:
        with pa.ipc.new_file(temporary, ENCODED_SCHEMA) as output:
            for name, row in _examples(root, source, tokenizer, base.tokenizer_sha256, held, stats):
                tokens, mask = row['tokens'], row['loss_mask']
                if len(tokens) > base.config.context_length + 1:
                    stats['over_context'] += 1
                    continue
                if (len(mask) != len(tokens) or mask[0] or not mask[-1]
                        or tokens[-1] not in (ids['<END_OF_DOCUMENT>'], ids['<EXECUTE>'])):
                    raise ValueError(f'Incomplete {name} row in {source}')
                turns = tokens.count(ids['<ASSISTANT>']) if source in CHAT else 1
                stats['rows'] += 1
                stats['inputs'] += len(tokens) - 1
                stats['targets'] += sum(mask) + turns - 1
                stats['turns'] += turns
                stats['longest'] = max(stats['longest'], len(tokens) - 1)
                stats['multi_user'] += tokens.count(ids['<USER>']) > 1
                stats['with_thought'] += ids['<THINK>'] in tokens
                counts[name] += 1
                batch.append({'schema_id': name, 'tokens': tokens, 'loss_mask': mask})
                if len(batch) == 512:
                    output.write_batch(pa.RecordBatch.from_pylist(batch, schema=ENCODED_SCHEMA))
                    batch.clear()
                if stats['rows'] % 25000 == 0:
                    print('PACKING', source, stats['rows'], flush=True)
            if batch:
                output.write_batch(pa.RecordBatch.from_pylist(batch, schema=ENCODED_SCHEMA))
        if not counts:
            raise ValueError(f'No eligible training data for {source}')
        if source == 'smol' and (missing := overnight_dialogues.smol_labels(root) - counts.keys()):
            raise ValueError(f'Entire Smol-SmolTalk categories excluded: {sorted(missing)}')
        temporary.flush()
        path.hardlink_to(temporary.name)
    info = {'identity': identity, 'sha256': _sha256(path), 'stats': stats, 'counts': counts}
    with receipt.open('x') as out:
        json.dump(info, out, indent=2)
    print('PACKED', source, dict(stats), dict(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('sources', nargs='*', metavar='SOURCE')
    args = parser.parse_args()
    for name in args.sources or SOURCES:
        if name not in SOURCES and name not in CHAT:
            parser.error(f'Unknown training source: {name}')
        pack(args.root, args.work, name)
