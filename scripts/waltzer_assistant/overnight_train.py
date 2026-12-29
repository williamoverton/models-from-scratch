"""Prepare a matched continuation from open recovery. Only the train subcommand updates weights.

uv run --locked python scripts/waltzer_assistant/overnight_train.py prepare ROOT WORK
uv run --locked python scripts/waltzer_assistant/overnight_train.py train ROOT WORK ordinary --steps 8000
"""

import argparse
import json
import signal
import sys
from collections import Counter, defaultdict
from itertools import islice
from math import isfinite
from pathlib import Path
from random import Random
from threading import Event

import posttrain
import pyarrow as pa
from conversation_pack import normalized
from foundation_data import _rows
from model_tokenizer import Tokenizer
from overnight_loss import Objective, assess, followup
from overnight_pack import CHAT, LAB, SOURCES, _reserved_digest, held_out, resolved
from shared._checkpoint_io import lock_run
from smol_chat import conversation
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase, load_assistant

PARENT = 'open-recovery-20261228/step-2560.pt'
RECOVERY = '4b59b35d0b8a0e624551d768c1be17e62ecb9bd02805f3c6b670714997a4d3c1'
SEED = 281228
BATCH = 3
PILOT = 8000
BALANCED = {'smol': 5, 'wildchat': 3, 'oasst2': 1, 'reading': 4, 'reasoning': 2, 'tools': 3, 'format': 1, 'logic': 1}
MIXES = {'balanced': BALANCED,
         'grounded': {**BALANCED, 'smol': 4, 'wildchat': 2, 'reading': 6},
         'retention': {**BALANCED, 'smol': 4, 'wildchat': 2, 'tools': 4, 'format': 2}}
# Put replacement slots first so paired runs shuffle their shared sources identically.
COMPACT = {'simple': 5, **BALANCED, 'smol': 2, 'wildchat': 1}
ANCHORED = {'fields': 8, 'forage': 2, 'simple': 1, 'smol': 1, 'wildchat': 1, 'oasst2': 1,
            'reading': 2, 'reasoning': 2, 'logic': 1, 'tools': 1}
TRAIN_MIXES = {**MIXES, 'personal': {'hicupid': 3, **BALANCED, 'smol': 2},
               'compact': COMPACT, 'memory': {'forage': 1, **COMPACT, 'simple': 4}, 'anchored': ANCHORED}


class Pool:
    """Shuffle row indices, keeping variable-length examples on disk until drawn."""

    def __init__(self, path, receipt):
        if _sha256(path) != receipt['sha256']:
            raise ValueError(f'Changed data: {path}')
        self.sha256 = receipt['sha256']
        self.table = pa.ipc.open_file(pa.memory_map(str(path))).read_all()
        if len(self.table) != receipt['stats']['rows'] or not len(self.table):
            raise ValueError(f'Invalid pool: {path}')
        self.indices = list(range(len(self.table)))
        Random(f'{SEED}:{path.stem}').shuffle(self.indices)

    def draw(self, update):
        """Cycle sources independently without dropping an incomplete final batch."""
        start = update * BATCH
        return [self.table.slice(self.indices[i % len(self.indices)], 1).to_pylist()[0]
                for i in range(start, start + BATCH)]


def draws(pools, mix, position):
    """The per-source update counts determine the next block, slot and exact batch."""
    counts = Counter(position)
    order = list(Counter(mix).elements())
    block, offset = divmod(counts.total(), len(order))
    while True:
        shuffled = order.copy()
        Random(SEED + block).shuffle(shuffled)
        for source in shuffled[offset:]:
            rows = pools[source].draw(counts[source])
            counts[source] += 1
            yield dict(counts), source, rows
        block += 1
        offset = 0


def load_course(root, work, mix=BALANCED):
    """Validate the frozen pilot course and any additional pools requested for this run."""
    lab = root / LAB
    base = ToolBase.load(lab / 'base')
    base.read_tokenizer()
    if _sha256(lab / PARENT) != RECOVERY:
        raise ValueError('Expected the frozen 127,656-update THINK assistant')
    panels = {name: _sha256(work / f'{name}.jsonl') for name in ('dev', 'confirm')}
    reserved, _ = held_out(root, work)
    exclusions = _reserved_digest(reserved)
    receipts, pools = {}, {}
    for source in dict.fromkeys((*SOURCES, *mix)):
        path = work / f'{source}.json'
        info = json.loads(path.read_bytes())
        identity = info['identity']
        files = resolved(identity['panels'])
        if (identity['tokenizer'] != base.tokenizer_sha256 or identity['reserved'] != exclusions or
                any(files.get((work / f'{name}.jsonl').resolve()) != digest for name, digest in panels.items())):
            raise ValueError(f'Different tokenizer or panel for {source}')
        if source in SOURCES:
            receipts[source] = _sha256(path)
        pools[source] = Pool(work / f'{source}.arrow', info)
    course = {'parent': RECOVERY, 'tokenizer': base.tokenizer_sha256, 'pools': receipts,
              'panels': panels, 'seed': SEED, 'batch': BATCH, 'mixes': MIXES}
    return base, pools, course


def test_histories(root, work, tokenizer, context):
    """Use official Smol test conversations outside the selection and confirmation panels."""
    held, _ = held_out(root, work)
    examples = []
    for case in _rows(root / 'assistant-rd-20261225/sources', 'smol-smoltalk', 'test'):
        messages = case['messages']
        questions = {normalized(m['content']) for m in messages if m['role'] == 'user'}
        if len(questions) < 2 or not held.isdisjoint(questions):
            continue
        row = conversation(tokenizer, messages)
        if len(row['tokens']) <= context + 1 and followup(row['tokens'], tokenizer.control_token_ids):
            examples.append(row)
            held.update(questions)
            if len(examples) == 64:
                return examples
    raise ValueError('Not enough distinct multi-turn test conversations')


def preview(pools, tokenizer, context):
    """Count the actual paired pilot draws, including real stop labels and all long records."""
    totals = defaultdict(Counter)
    for _, source, rows in islice(draws(pools, BALANCED, {}), PILOT):
        obj = Objective(rows, tokenizer, source in CHAT, 'history')
        if max(obj.lengths) > context or min(obj.counts) <= 0:
            raise ValueError(f'Invalid complete example in {source}')
        totals[source].update(updates=1, rows=len(rows), inputs=sum(obj.lengths), targets=obj.total,
                              followups=sum(turn is not None for turn in obj.turns))
    return totals


def prepare(root, work):
    """Materialize the recipe and a forward-only baseline; no optimizer or run directory."""
    base, pools, course = load_course(root, work)
    parent = root / LAB / PARENT
    state = posttrain._state(parent)
    print('RECOVERY', state['total'], 'updates, optimizer states', len(state['optimizer']['state']),
          'FP16 scale', state['scaler']['scale'], 'CUDA RNG bytes', state['cuda_random'].numel(), flush=True)
    model, tokenizer = load_assistant(root / LAB, parent)
    examples = test_histories(root, work, tokenizer, base.config.context_length)
    probe = work / 'followups.jsonl'
    data = ''.join(json.dumps(row) + '\n' for row in examples).encode()
    if probe.exists() and probe.read_bytes() != data:
        raise ValueError('Held-out histories changed')
    if not probe.exists():
        probe.write_bytes(data)
    course['probe'] = _sha256(probe)
    course['pilot'] = preview(pools, tokenizer, base.config.context_length)
    print('PAIRED PILOT', json.dumps(course['pilot']), flush=True)
    baseline = assess(model, examples, tokenizer)
    if not all(map(isfinite, baseline.values())):
        raise FloatingPointError('Non-finite recovery baseline')
    path = work / 'course.json'
    if path.exists() and json.loads(path.read_bytes()) != course:
        raise ValueError('Different course already exists; choose a fresh work directory')
    if not path.exists():
        path.write_text(json.dumps(course, indent=2) + '\n')
    (work / 'followups-baseline.json').write_text(json.dumps(baseline, indent=2) + '\n')
    print('READY', path, 'supplied histories', baseline, flush=True)


def train(args, stop):
    """Resume the named run, or fork an immutable parent with its optimizer and source counts."""
    root, work = args.root, args.work
    lab = root / LAB
    mix = TRAIN_MIXES[args.mix]
    base, pools, course = load_course(root, work, mix)
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    path = work / 'course.json'
    frozen = json.loads(path.read_bytes())
    probe = work / 'followups.jsonl'
    if any(frozen[key] != value for key, value in course.items()) or frozen['probe'] != _sha256(probe):
        raise ValueError('Training inputs differ from the prepared course')
    with probe.open('rb') as stream:
        examples = list(map(json.loads, stream))
    identity = {'course': _sha256(path), 'variant': args.variant, 'mix': args.mix,
                'extra_pools': {name: pools[name].sha256 for name in mix if name not in SOURCES},
                'code': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                         ('overnight_train', 'overnight_loss', 'posttrain', 'smol_chat', 'open_trace_train')}}
    parent = args.parent or lab / PARENT
    start = {}
    if parent.resolve() != (lab / PARENT).resolve():
        if not parent.match('step-*.pt') or parent.resolve().parents[1] != lab.resolve():
            raise ValueError('Use a frozen step from this lab, never latest.pt')
        state = posttrain._state(parent)
        if state['identity'].get('course') != identity['course']:
            raise ValueError('Parent is not a continuation of this course')
        start = state['position']

    def batches(position, _model):
        """Only a successful update commits the next position in the shared trainer."""
        for cursor, source, rows in draws(pools, mix, position or start):
            yield cursor, source, rows, Objective(rows, tokenizer, source in CHAT, args.variant)

    name = args.run or f'{work.name}-{args.variant}'
    run = lab / name
    if run.is_symlink() or run.resolve().parent != lab.resolve() or run.resolve() == parent.parent.resolve():
        raise ValueError('Use a separate run directory in the THINK lab')
    run.mkdir(exist_ok=True)
    with lock_run(run):
        latest = run / 'latest.pt'
        if not latest.exists() and any(p.name != 'progress.jsonl' for p in run.iterdir()):
            raise ValueError('Refusing to overwrite an existing directory')
        if args.minutes:
            signal.setitimer(signal.ITIMER_REAL, args.minutes * 60)
        posttrain.train_batches(base, args.steps, parent, run, args.rate, args.save_every, identity,
                                batches, lambda model: assess(model, examples, tokenizer), stop=stop, batch_size=BATCH)
        if latest.exists():
            step = posttrain._state(latest)['step']
            snapshot = run / f'step-{step}.pt'
            if not snapshot.exists():
                snapshot.hardlink_to(latest)
            print('SNAPSHOT', snapshot, flush=True)


def main():
    """Never enter training implicitly. The step endpoint and session timer are opt-in."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stage = commands.add_parser('prepare')
    run = commands.add_parser('train')
    for command in (stage, run):
        command.add_argument('root', type=Path)
        command.add_argument('work', type=Path)
    run.add_argument('variant', choices=('ordinary', 'history', 'turns', 'context'))
    run.add_argument('--run')
    run.add_argument('--parent', type=Path)
    run.add_argument('--mix', choices=TRAIN_MIXES, default='balanced')
    run.add_argument('--rate', type=float, default=5e-6)
    run.add_argument('--steps', type=int, default=sys.maxsize)
    run.add_argument('--save-every', type=int, default=4000)
    run.add_argument('--minutes', type=int)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.root, args.work)
        return
    if (args.steps < 1 or args.save_every < 1 or not isfinite(args.rate) or args.rate <= 0
            or (args.minutes is not None and args.minutes < 1)):
        parser.error('Steps, save interval, learning rate and optional minutes must be positive')
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, lambda *_: stop.set())
    train(args, stop)


if __name__ == '__main__':
    main()
