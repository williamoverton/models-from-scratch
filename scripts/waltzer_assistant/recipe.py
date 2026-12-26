"""Replay the successful assistant curriculum on another compatible FP32 Waltzer base.

uv run --locked python scripts/waltzer_assistant/recipe.py pack "$plain" "$think" "$pack"
uv run --locked python scripts/waltzer_assistant/recipe.py run "$pack" "$base" "$work" --through route-shuffle
See src/waltzer/docs/assistant-recipe.md for branch choices, costs and evaluation.
"""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import posttrain
import think_base
from shared._checkpoint_io import lock_run
from tool_calling.prepare_data import _sha256
from tool_calling.settings import ADAMW_OPTIONS, ToolSettings
from tool_calling.tool_base import ToolBase

# Successful updates, not rows. Keep the optimizer within a phase, never across the vocabulary change.
FOUNDATION = {
    'warm': (4000, 3e-5), 'words': (16000, 3e-5), 'transfer-words': (24000, 3e-5),
    'varied-words': (8000, 3e-5), 'dispatch-words': (20000, 3e-5), 'worked-words': (16000, 3e-5),
    'uniform-words': (12000, 3e-5), 'ordinary-words': (18000, 3e-5), 'neighbour-words': (8000, 3e-5),
    'school-words': (16000, 3e-5), 'named-words': (10000, 3e-5), 'combined-words': (12000, 1.5e-5),
}
PLANNING = {
    'broad-direct': (8000, 2e-5), 'balance-subtotal': (6000, 2e-5), 'ledger-subtotal': (3000, 2e-5),
    'route-shuffle': (6000, 2e-5), 'focus-many': (4800, 1.5e-5), 'focus-manual': (4800, 1e-5),
}
# Contracts vary the keys instead of teaching a single format. Specialists used the fixed-key parent.
SPECIALISTS = ('focus-role-sparse', 'focus-tool-direct', 'focus-tool-mode', 'focus-tool-map')
STAGES = FOUNDATION | PLANNING | {name: (6000, 1e-5) for name in ('focus-format', 'focus-contracts', *SPECIALISTS)}


def _schedule(through):
    """Stop at the requested immutable checkpoint, omitting every competing branch."""
    for name in (*FOUNDATION, *PLANNING):
        yield name
        if name == through:
            return
    if through in SPECIALISTS:
        yield 'focus-format'
    yield through


def _read(path):
    """Read one local manifest or sidecar."""
    return json.loads(path.read_bytes())


def pack(plain, think, destination):
    """Preserve the lesson draws, masks and evaluation lock, without any model or optimizer files."""
    base_hash = _sha256(plain / 'base/tokenizer.json')
    expanded_hash = _sha256(think / 'base/tokenizer.json')
    origin = _read(think / 'origin.json')
    if (origin['identity']['tokenizer'] != base_hash or origin['new']['tokenizer'] != expanded_hash
            or origin['identity']['plan'] != _sha256(plain / 'combined-words.jsonl')):
        raise ValueError('These labs do not share the combined-words fork')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / 'data'
        staged.mkdir()
        lock = copyfile(think / 'focus-lock.json', staged / 'focus-lock.json')
        if _read(lock)['tokenizer'] != expanded_hash:
            raise ValueError('Evaluation lock belongs to a different tokenizer')
        manifest = {'plain': base_hash, 'think': expanded_hash, 'lock': _sha256(lock), 'stages': {}}
        for name, (steps, rate) in STAGES.items():
            source, tokenizer = (plain, base_hash) if name in FOUNDATION else (think, expanded_hash)
            sidecar = copyfile(source / f'{name}.json', staged / f'{name}.json')
            plan = copyfile(source / f'{name}.jsonl', staged / f'{name}.jsonl')
            info = _read(sidecar)
            available = sum(c['updates'] for c in info['counts'].values())
            if info['tokenizer'] != tokenizer or _sha256(plan) != info['sha256'] or available < steps:
                raise ValueError(f'Incompatible or incomplete source plan: {name}')
            manifest['stages'][name] = {'updates': steps, 'rate': rate, 'sidecar': _sha256(sidecar)}
        (staged / 'recipe.json').write_text(json.dumps(manifest, indent=2) + '\n')
        think_base._publish(staged, destination)
    print('PACKED', destination, _sha256(destination / 'recipe.json'))


def _inputs(data, through):
    """Verify the complete requested path before spending GPU time on an earlier phase."""
    manifest = _read(data / 'recipe.json')
    if _sha256(data / 'focus-lock.json') != manifest['lock']:
        raise ValueError('Evaluation lock changed')
    for name in _schedule(through):
        stage = manifest['stages'][name]
        sidecar = data / f'{name}.json'
        if (stage['updates'], stage['rate']) != STAGES[name] or _sha256(sidecar) != stage['sidecar']:
            raise ValueError(f'Schedule or sidecar changed: {name}')
        info = _read(sidecar)
        tokenizer = manifest['plain' if name in FOUNDATION else 'think']
        if info['tokenizer'] != tokenizer or _sha256(data / f'{name}.jsonl') != info['sha256']:
            raise ValueError(f'Tokenizer or plan changed: {name}')
    return manifest


def _foundation(data, base, work, manifest):
    """Bind a fresh workspace to its own release, not to the experiment that produced the lessons."""
    source = ToolBase.load(base)
    source.read_tokenizer()
    if source.tokenizer_sha256 != manifest['plain'] or source.vocab_size != 32768 or source.eod_token_id != 32767:
        raise ValueError('A different tokenizer requires re-encoding the source examples')
    lab = work / 'plain'
    identity = {'recipe': _sha256(data / 'recipe.json'), 'base': _sha256(base / 'model.safetensors'),
                'config': _sha256(base / 'config.json')}
    if not lab.exists():
        with TemporaryDirectory(dir=work) as temp:
            staged = Path(temp) / 'plain'
            (staged / 'base').mkdir(parents=True)
            for filename in ('config.json', 'tokenizer.json', 'model.safetensors'):
                copyfile(base / filename, staged / 'base' / filename)
            (staged / 'inputs.json').write_text(json.dumps(identity, indent=2) + '\n')
            think_base._publish(staged, lab)
    if (_read(lab / 'inputs.json') != identity or _sha256(lab / 'base/config.json') != identity['config']
            or _sha256(lab / 'base/model.safetensors') != identity['base']
            or _sha256(lab / 'base/tokenizer.json') != manifest['plain']):
        raise ValueError('The release or curriculum changed. Use a fresh workspace.')
    return lab


def _planning(work, parent, manifest):
    """Migrate exactly this run's last plain checkpoint. Restore no incompatible Adam moments."""
    lab = work / 'think'
    config = _sha256(work / 'plain/base/config.json')
    checkpoint = _sha256(parent)
    if not lab.exists():
        think_base.fork(parent, lab, checkpoint_sha256=checkpoint, config_sha256=config,
                        step=FOUNDATION['combined-words'][0])
    origin = _read(lab / 'origin.json')
    if (origin['sha256'] != checkpoint or origin['config_sha256'] != config
            or _sha256(lab / 'base/model.safetensors') != origin['new']['base']
            or _sha256(lab / 'base/config.json') != origin['new']['config_sha256']
            or _sha256(lab / 'base/tokenizer.json') != manifest['think']):
        raise ValueError('Planning weights do not belong to this foundation')
    return lab


def _attach(source, lab):
    """Keep the shared data outside per-model output directories."""
    path = lab / source.name
    if not path.is_symlink() and not path.exists():
        path.symlink_to(source.resolve(strict=True))
    elif not path.samefile(source):
        raise ValueError(f'Unexpected file in recipe workspace: {path}')


def _completed(lab, name, parent, total, path):
    """Never skip a stage on filename alone. Check the actual chain and optimizer settings."""
    steps, rate = STAGES[name]
    state = posttrain._state(path)
    meta = state['identity']
    settings = ToolSettings(learning_rate=rate)
    if (state['step'] != steps or state['total'] != total or meta['rate'] != rate
            or meta['parent'] != (_sha256(parent) if parent else None)
            or meta['base'] != _sha256(lab / 'base/model.safetensors')
            or meta['tokenizer'] != _sha256(lab / 'base/tokenizer.json')
            or meta['plan'] != _read(lab / f'{name}.json')['sha256'] or meta['adamw'] != ADAMW_OPTIONS
            or meta['batch'] != settings.batch_size or meta['warmup'] != settings.warmup_steps):
        raise ValueError(f'Checkpoint does not match the recipe: {path}')


def _stage(lab, name, parent, total):
    """Resume one plan or finish publishing its last atomic save after an interruption."""
    steps, rate = STAGES[name]
    directory = lab / name
    directory.mkdir(exist_ok=True)
    target = directory / f'step-{steps}.pt'
    latest = directory / 'latest.pt'
    with lock_run(directory):
        if not target.exists():
            if latest.exists() and posttrain._state(latest)['step'] == steps:
                _completed(lab, name, parent, total, latest)
                target.hardlink_to(latest)
                return target
            posttrain.train(lab, name, steps, parent, directory, rate, steps // 2)
        _completed(lab, name, parent, total, target)
    return target


def run(data, base, work, through):
    """Resume the current plan; an explicit endpoint prevents an accidental full replay."""
    manifest = _inputs(data, through)
    work.mkdir(parents=True, exist_ok=True)
    with lock_run(work):
        lab = _foundation(data, base, work, manifest)
        parent, total = None, 0
        for name in _schedule(through):
            if name == 'broad-direct':
                lab = _planning(work, parent, manifest)
                _attach(data / 'focus-lock.json', lab)
                parent, total = None, 0
            for suffix in ('.json', '.jsonl'):
                _attach(data / (name + suffix), lab)
            total += STAGES[name][0]
            parent = _stage(lab, name, parent, total)
            print('READY', parent, flush=True)


def compare(checkpoints):
    """Reuse matching development reports; generate missing predictions without opening confirmation."""
    import cf_route_score
    import cf_score
    import cf_subtotal
    import focus_binding
    import focus_panel

    panels = {
        'focus-dev': list(focus_panel.cases('dev')),
        'focus-order': list(focus_binding.order_panel()),
        'subtotal': list(cf_subtotal.cases()),
    }
    hashes = {key: focus_panel._digest(rows) for key, rows in panels.items()}
    for path in checkpoints:
        lab = path.parents[1]
        if path.name == 'latest.pt' or focus_panel.locked(lab)['panels']['dev'] != hashes['focus-dev']:
            raise ValueError(f'Use a frozen planning checkpoint with the same development lock: {path}')
        digest = _sha256(path)
        reports = {}
        for key, rows in panels.items():
            dest = lab / 'reports' / f'{key}-{path.parent.name}-{path.stem}.json'
            if not dest.exists():
                score = cf_score.evaluate if key == 'subtotal' else cf_route_score._score
                score(lab, path, key, rows)
            report = _read(dest)
            if report['sha256'] != digest or report['panel'] != hashes[key]:
                raise ValueError(f'Checkpoint or questions changed: {dest}')
            reports[key] = report
        dev = reports['focus-dev']
        counts = dev['total']
        order = reports['focus-order']['total']
        # The same request should change action only when the supplied fact answers it.
        evidence = {key for key, session in dev['sessions'].items() if session['request']}
        early = redundant = 0
        for row in dev['rows']:
            if row['task'] == 'ask':
                early += row['called']
            if row['task'] == 'known':
                redundant += row['called']
            if row['task'] in ('known', 'detail') and not row['ok']:
                evidence.discard(row['pair'])
        correct, groups = reports['subtotal']['groups']['all']
        print('COMPARE', path, f"exact={counts['ok']}/{counts['n']}",
              f"invalid={counts['n'] - counts['valid']}/{counts['n']}",
              f"both_paths={counts['both']}/{counts['episodes']}",
              f"premature={early}/{counts['episodes']}",
              f"redundant={redundant}/{counts['episodes']}",
              f"evidence_trios={len(evidence)}/{counts['episodes']}",
              f"all_orders={order['complete']}/{order['groups']}",
              f'balance_groups={correct}/{groups}', flush=True)


def main():
    """Separate offline packing and validation from explicit CUDA training."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    collect = commands.add_parser('pack', help='Create a standalone data pack from prepared labs')
    for key in ('plain', 'think', 'destination'):
        collect.add_argument(key, type=Path)
    measure = commands.add_parser('compare', help='Score development, order and arithmetic retention only')
    measure.add_argument('checkpoints', type=Path, nargs='+')
    for action in ('verify', 'run'):
        command = commands.add_parser(action)
        command.add_argument('data', type=Path)
        if action == 'run':
            command.add_argument('base', type=Path)
            command.add_argument('work', type=Path)
        command.add_argument('--through', required=True, choices=tuple(STAGES))
    args = parser.parse_args()
    if args.command == 'pack':
        pack(args.plain, args.think, args.destination)
    elif args.command == 'compare':
        compare(args.checkpoints)
    elif args.command == 'verify':
        _inputs(args.data, args.through)
        for name in _schedule(args.through):
            print(name, *STAGES[name])
    else:
        run(args.data, args.base, args.work, args.through)


if __name__ == '__main__':
    main()
