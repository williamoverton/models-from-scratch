"""Read one pass of the frozen assistant curricula and upstream training splits."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from cf_plan import completion, lesson, prefix
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256
from tool_rl_episode import decisions, split_rows

# Select original lessons only, not the nested replay batches from earlier stages.
_PLANS = {
    'reading': {'release-boundary-20261227': ('coqa-open', 'coqa-next')},
    'fields': {'release-fields-20261227': None},
    'tools': {'release-fields-20261227': ('service-call', 'not-offered')},
    'logic': {
        'broad-think': ('logic', 'semantics'),
        'route-shuffle': ('route_user', 'route_tool'),
        'focus-format': ('motion',),
        'balance-subtotal': ('balances',),
        'ledger-subtotal': ('balances',),
    },
    'format': {},
}
_READING = ('span', 'missing', 'yes', 'no')
_FORMAT = {'smol-smoltalk': 'smol-constraints', 'tulu-3-sft-personas-instruction-following': 'tulu'}


def _shards(old, manifest):
    """Use the original source inventory so missing train shards cannot go unnoticed."""
    for folder, category in _FORMAT.items():
        for name, digest in sorted(manifest['sources'].items()):
            if name.startswith(f'{folder}/data/train-') and name.endswith('.parquet'):
                yield category, old / 'sources' / name, digest


def paths(root: Path, source: str) -> list[Path]:
    """List data and identity files for the packing receipt."""
    lab = root / 'assistant-think-20261225'
    old = root / 'assistant-rd-20261225'
    files = [lab / 'base/tokenizer.json', lab / 'origin.json']
    for name in _PLANS[source]:
        files.extend([lab / f'{name}.json', lab / f'{name}.jsonl'])
    if source == 'tools':
        course = root / 'tool-rl-20261227'
        files.extend([course / 'manifest.json', course / 'train.jsonl'])
    if source in ('reading', 'format'):
        manifest = old / 'pool/manifest.json'
        files.append(manifest)
        if source == 'reading':
            files.extend(old / f'pool/train-{kind}.jsonl' for kind in _READING)
        else:
            files.extend(path for _, path, _ in _shards(old, json.loads(manifest.read_bytes())))
    return files


def _decision(tokenizer, case, index):
    """Earlier answers, calls and observations belong entirely to the masked history."""
    messages = case['messages']
    prompt = prefix(tokenizer, {'tools': case['tools'], 'messages': messages[:index]})
    return lesson(prompt, completion(tokenizer, messages[index]))


def _formats(old, manifest, tokenizer):
    """Keep whole instructions and answers; context fit is decided at packing time."""
    for category, path, digest in _shards(old, manifest):
        if _sha256(path) != digest:
            raise ValueError(f'Changed training shard: {path}')
        smol = category == 'smol-constraints'
        columns = ['messages', 'source'] if smol else ['messages']
        for batch in pq.ParquetFile(path).iter_batches(2048, columns=columns):
            if smol:
                # The upstream source label drops the second s in constraints.
                labels = batch.column('source').to_pylist()
                batch = batch.filter(pa.array([label == 'smol-contraints' for label in labels]))
            for messages in batch.column('messages').to_pylist():
                if [m['role'] for m in messages] != ['user', 'assistant']:
                    raise ValueError(f'Expected an instruction and response in {path}')
                yield category, _decision(tokenizer, {'tools': [], 'messages': messages}, 1)


def lessons(root: Path, tokenizer, source: str):
    """Yield one complete final decision at a time, retaining native THINK operations."""
    lab = root / 'assistant-think-20261225'
    native = lab / 'base/tokenizer.json'
    digest = json.loads((lab / 'origin.json').read_bytes())['new']['tokenizer']
    if _sha256(native) != digest or tokenizer != Tokenizer.load(native):
        raise ValueError('Expected the original THINK tokenizer')
    for name, families in _PLANS[source].items():
        path = lab / f'{name}.jsonl'
        info = json.loads(path.with_suffix('.json').read_bytes())
        if info['tokenizer'] != digest or _sha256(path) != info['sha256']:
            raise ValueError(f'Changed training plan: {path}')
        with path.open('rb') as stream:
            for family, rows in map(json.loads, stream):
                if family != 'rehearsal' and (families is None or family in families):
                    category = name if family == 'balances' else family
                    for row in rows:
                        yield category, row

    if source == 'tools':
        for case in split_rows(root / 'tool-rl-20261227', 'train', digest):
            for step, index in enumerate(decisions(case)):
                category = 'workflow-first'
                if step:
                    category = 'workflow-later' if 'tool_call' in case['messages'][index] else 'workflow-result'
                yield category, _decision(tokenizer, case, index)
    elif source in ('reading', 'format'):
        old = root / 'assistant-rd-20261225'
        manifest = json.loads((old / 'pool/manifest.json').read_bytes())
        if source == 'format':
            yield from _formats(old, manifest, tokenizer)
            return
        for kind in _READING:
            path = old / f'pool/train-{kind}.jsonl'
            if _sha256(path) != manifest['pools'][path.name]['sha256']:
                raise ValueError(f'Changed reading pool: {path}')
            with path.open('rb') as stream:
                for case in map(json.loads, stream):
                    yield kind, _decision(tokenizer, case, -1)
