"""Pack complete UltraFeedback training pairs for general assistant experiments, without a GPU.

uv run --locked python scripts/waltzer_assistant/broad_pairs.py ROOT DATASET OUTPUT \
    --exclude POOLS --exclude PANEL --reserved ADDITIONAL_REQUESTS.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
from cf_plan import completion, prefix
from conversation_pack import normalized
from model_tokenizer import Tokenizer
from overnight_pack import LAB, _reserved_digest, held_out
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase

# HuggingFaceH4/ultrafeedback_binarized at 3949bf5f8c17c394422ccfab0c31ea9c20bdeb85.
SPLITS = {'train': '0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8',
          'test': 'e9dab2789f419d4204d73ec2c860af6d88d466b906e0109e69b96075467eb389'}


def prepare(args):
    """Keep the shared user prefix once and both complete replies with their true stop."""
    base = ToolBase.load(args.root / LAB / 'base')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    paths = {part: args.dataset / f'data/{part}_prefs-00000-of-00001.parquet' for part in SPLITS}
    if any(_sha256(path) != SPLITS[part] for part, path in paths.items()):
        raise ValueError('Expected the pinned UltraFeedback preference splits')
    report = args.output.with_suffix('.json')
    if args.output.suffix != '.jsonl' or args.output.exists() or report.exists():
        raise ValueError('Choose an unused .jsonl path')

    # The test replies never enter training, even as rejected answers.
    held = {normalized(q) for q in pq.read_table(paths['test'], columns=['prompt'])['prompt'].to_pylist()}
    for directory in args.exclude:
        held.update(held_out(args.root, directory)[0])
    if args.reserved:
        held.update(map(normalized, json.loads(args.reserved.read_bytes())))
    table = pq.read_table(paths['train'], columns=['chosen', 'rejected', 'score_chosen', 'score_rejected'])
    order = list(range(len(table)))
    Random(args.seed).shuffle(order)
    stats = Counter()
    seen = set()
    with NamedTemporaryFile(dir=args.output.parent, mode='w') as stream:
        for index in order:
            row = table.slice(index, 1).to_pylist()[0]
            if row['score_chosen'] <= row['score_rejected']:
                stats['no_strict_preference'] += 1
                continue
            user, good = row['chosen']
            other, bad = row['rejected']
            if user != other or user['role'] != 'user' or good['role'] != 'assistant' or bad['role'] != 'assistant':
                raise ValueError(f'Unmatched pair at row {index}')
            key = normalized(user['content'])
            if key in held or key in seen:
                stats['reserved' if key in held else 'duplicate'] += 1
                continue
            if not key or not good['content'].strip() or not bad['content'].strip():
                stats['empty'] += 1
                continue
            prompt = prefix(tokenizer, {'messages': [user], 'tools': []})
            chosen, rejected = completion(tokenizer, good), completion(tokenizer, bad)
            if chosen == rejected:
                stats['identical'] += 1
                continue
            if len(prompt) + max(len(chosen), len(rejected)) > base.config.context_length + 1:
                stats['over_context'] += 1
                continue
            seen.add(key)
            stats.update(pairs=1, prompt_tokens=len(prompt), chosen_tokens=len(chosen),
                         rejected_tokens=len(rejected), chosen_longer=len(chosen) > len(rejected))
            pair = {'index': index, 'prompt': prompt, 'chosen': chosen, 'rejected': rejected}
            print(json.dumps(pair, separators=(',', ':')), file=stream)
        stream.flush()
        args.output.hardlink_to(stream.name)
    info = {'sha256': _sha256(args.output), 'tokenizer': base.tokenizer_sha256, 'splits': SPLITS,
            'reserved': _reserved_digest(held), 'seed': args.seed, 'pairs': len(seen), 'stats': stats}
    with report.open('x') as out:
        json.dump(info, out, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'dataset', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--exclude', action='append', type=Path, required=True)
    parser.add_argument('--reserved', type=Path, help='Additional JSON array of user requests to reserve')
    parser.add_argument('--seed', type=int, default=291229)
    prepare(parser.parse_args())
