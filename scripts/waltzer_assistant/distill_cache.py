"""Score complete reference replies with LFM3, without generating them one token at a time.

uv run --locked --group distillation python scripts/waltzer_assistant/distill_cache.py "$lab" "$seeds" "$cache"
Repeat the same command after interruption. Training requires the final manifest.json.
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch
from cf_plan import _key
from distill_alignment import CommonSupport
from distill_data import (
    CACHE_FORMAT,
    TEACHER,
    encode,
    exclusion_hash,
    exclusions,
    pack,
    read_seeds,
    verify_parts,
)
from distill_lfm import LFM3
from lesson_plan import BATCH
from model_tokenizer import Tokenizer
from shared._checkpoint_io import atomic_save, lock_run
from shared.precision import amp_dtype
from tool_calling.prepare_data import _sha256

SHARD_ROWS = 240


def _publish(path, data):
    """Publish the cursor only after its complete shard has been closed and hashed."""
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')
    Path(out.name).replace(path)


def _source(lab, path, excluded, top_k, batch_size):
    """Bind the seed text, split, tokenizer, runtime and scoring recipe to every resumed pass."""
    count, digest = 0, sha256()
    with path.open('rb') as stream:
        for line in stream:
            count += 1
            digest.update(line)
    if not count or count % BATCH or batch_size < 1 or not 1 <= top_k <= 512:
        raise ValueError(f'Use whole {BATCH}-row student batches, positive teacher batch size and top-k 1..512')
    source = {'format': CACHE_FORMAT, 'rows': count, 'seeds': digest.hexdigest(), 'excluded': exclusion_hash(excluded),
              'tokenizer': _sha256(lab / 'base/tokenizer.json'), **TEACHER, 'transformers': version('transformers'),
              'torch': str(torch.__version__), 'dtype': str(amp_dtype()), 'top_k': top_k,
              'teacher_batch': batch_size, 'shard_rows': SHARD_ROWS}
    sidecar = path.with_suffix('.json')
    if sidecar.exists():
        data = json.loads(sidecar.read_bytes())
        if (data['sha256'] != source['seeds'] or data['tokenizer'] != source['tokenizer']
                or data['rows'] != count or data['excluded_sha256'] != source['excluded']):
            raise ValueError('Changed seed inventory, tokenizer or evaluation split')
        source['provenance'] = _sha256(sidecar)
    return source


def _record(stats, events, predictions, turn):
    """Separate coverage from confidence: explicit mass, reference NLL and stop probability."""
    s, t = events.student[:-1], events.teacher[:-1]
    stats.update(rows=1, teacher_tokens=len(turn.context) + len(turn.answer), spans=len(t),
                 teacher_agreement=float(events.agreement[:-1].sum()),
                 student_tokens=int(s.sum()), teacher_answer_tokens=len(turn.answer),
                 one_one=int(np.sum((s == 1) & (t == 1))), one_many=int(np.sum((s == 1) & (t > 1))),
                 many_one=int(np.sum((s > 1) & (t == 1))), many_many=int(np.sum((s > 1) & (t > 1))),
                 choices=int((events.ids[:-1] >= 0).sum()), explicit_mass=float(events.mass[:-1].sum()),
                 reference_nll=-float(predictions.observed[:-1].sum()), stop_mass=float(events.mass[-1, 0]))


def _score(pairs, teacher, alignment, top_k, batch_size, index):
    """Bucket teacher prefills by length, then batch students by target length to limit padding and dilution."""
    work = [(row, s, teacher.render(row)) for row, s in pairs]
    work.sort(key=lambda item: len(item[2].context) + len(item[2].answer))
    projected = []
    stats = defaultdict(Counter)
    for group in batched(work, batch_size):
        predictions = teacher.score([t for _, _, t in group], top_k)
        for (row, student, turn), scores in zip(group, predictions, strict=True):
            events = alignment.project(row['answer'].encode(), student.reply[:-1], turn.answer, scores)
            _record(stats[row['family']], events, scores, turn)
            projected.append((row, student, events))
    projected.sort(key=lambda item: ((len(item[1].work) + len(item[1].reply)) // 8, len(item[1].prompt)))
    batches = [pack(list(group)) for group in batched(projected, BATCH, strict=True)]
    Random(421 + index).shuffle(batches)
    return batches, stats


def describe(manifest):
    """Print per-family transfer coverage without exposing any conversation text."""
    families = defaultdict(Counter)
    for part in manifest['parts']:
        for family, counts in part['stats'].items():
            families[family].update(counts)
    for family, counts in sorted(families.items()):
        n = counts['spans']
        print(family, f"rows={counts['rows']} spans={n} matched_mass={counts['explicit_mass']/n:.3f}",
              f"split={1-counts['one_one']/n:.1%} events={counts['choices']/n:.1f}",
              f"agreement={counts['teacher_agreement']/n:.3f}",
              f"teacher_nll={counts['reference_nll']/counts['teacher_answer_tokens']:.3f}",
              f"stop={counts['stop_mass']/counts['rows']:.3f}")
    print('READY', manifest['source']['rows'], 'seeds;', len(manifest['parts']), 'shards')


def build(lab, seeds, directory, top_k, batch_size):
    """Resume only a matching incomplete inventory. Never rewrite a completed cache."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    excluded = exclusions(lab, tokenizer)
    source = _source(lab, seeds, excluded, top_k, batch_size)
    published, cursor = directory / 'manifest.json', directory / 'progress.json'
    current = published if published.exists() else cursor
    if current.exists():
        manifest = json.loads(current.read_bytes())
        if manifest['source'] != source:
            raise ValueError('Scoring inputs changed; use a new cache directory')
        verify_parts(directory, manifest)
        if current == published:
            describe(manifest)
            return
    else:
        if any(directory.iterdir()):
            raise ValueError('Use an empty cache directory')
        manifest = {'source': source, 'parts': []}
        _publish(cursor, manifest)

    teacher = LFM3()
    alignment = CommonSupport(tokenizer.vocabulary, teacher.vocab, tokenizer.control_token_ids['<END_OF_DOCUMENT>'],
                              teacher.stop)
    seen, consumed = set(), sha256()
    for i, rows in enumerate(batched(read_seeds(seeds, consumed), SHARD_ROWS)):
        start = monotonic()
        pairs = []
        for row in rows:
            student = encode(tokenizer, row, excluded)
            if student is None or (key := _key(student.prompt)) in seen:
                raise ValueError(f'Oversized, duplicate or held-out seed: {row["id"]}')
            seen.add(key)
            pairs.append((row, student))
        # A previous process may have seen a mid-run edit even if the file was later restored.
        if i < len(manifest['parts']):
            if manifest['parts'][i]['seed_prefix'] != consumed.hexdigest():
                raise ValueError(f'Shard {i} was scored on different seeds; use a new cache directory')
            continue
        batches, stats = _score(pairs, teacher, alignment, top_k, batch_size, i)
        path = directory / f'part-{i:05d}.pt'
        atomic_save(path, batches)
        elapsed = monotonic() - start
        part = {'rows': len(rows), 'seed_prefix': consumed.hexdigest(), 'sha256': _sha256(path),
                'stats': stats, 'seconds': elapsed}
        manifest['parts'].append(part)
        _publish(cursor, manifest)
        inputs = sum(c['teacher_tokens'] for c in stats.values())
        targets = sum(c['student_tokens'] for c in stats.values())
        print('SCORED', path.name, len(seen), '/', source['rows'], f'{inputs/elapsed:.0f} LFM3 input tokens/s',
              f'{targets/elapsed:.0f} Waltzer answer tokens/s',
              f'{torch.cuda.max_memory_allocated() // 2**20} MiB peak', flush=True)
    if len(seen) != source['rows'] or consumed.hexdigest() != source['seeds'] or _sha256(seeds) != source['seeds']:
        raise ValueError('Seed file changed while scoring')
    cursor.replace(published)
    describe(manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('seeds', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--top-k', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=4, help='Teacher prefills per batch')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with lock_run(args.cache):
        build(args.lab, args.seeds, args.cache, args.top_k, args.batch_size)
