"""Run one isolated Waltzer architecture trial or score a saved checkpoint on CUDA."""

import argparse
from dataclasses import asdict, fields, replace
import json
import os
from pathlib import Path
import socket
from threading import Event
from time import perf_counter

import torch

from shared.config import BlockReads, Hourglass, Integrated, Loop, ModelConfig, Parallel, Pyramid
from shared.headless import run_headless
from shared.model import PyramidCore, TransformerBlock
from shared.parallel_core import ParallelCore
from shared.precision import autocast

from .coherence import evaluate
from .config import PretrainConfig, PretrainSettings
from .context_quality import context_quality
from .copy_head import CopyConfig, CopyHierarchyConfig
from .draft import DraftConfig, build_model
from .hierarchy import HierarchyConfig, HierarchyModel, RoutedConfig
from .pretrain_checkpoint import LATEST
from .pretrain_packs import inspect_bundle
from .pretraining import run_pretraining


ROOT = Path('trained-models/waltzer-rd-20261218')
_BASE = ModelConfig()
_CORE = _BASE.block_schedule[3]


def _core(blocks, passes=2) -> ModelConfig:
    """Change only the repeated stack, retaining both outer stacks."""
    schedule = _BASE.block_schedule
    return replace(_BASE, block_schedule=(*schedule[:3], Loop(blocks, passes), *schedule[4:]))


def _pyramid(minimum: int, *, extra_pairs: int = 0) -> ModelConfig:
    """Keep the wings fixed and optionally extend the narrow stage on both sides."""
    wing = ('global', 'convolution', ('local', 64), 'convolution', 'convolution')
    wing += ('convolution', ('local', 64)) * extra_pairs
    down = (640, 320, 128, 64, max(minimum, 32)) + (minimum,) * (2 * extra_pairs)
    loop = Pyramid((*wing, 'global', *reversed(wing)), passes=2, widths=(*down, minimum, *reversed(down)))
    return replace(_BASE, embedding_dim=640, num_heads=10, feed_forward_dim=1152,
                   block_schedule=(*_BASE.block_schedule[:3], loop, *_BASE.block_schedule[4:]))


def _reads(model: ModelConfig, boundaries: tuple[int, ...], *, carry: bool = False) -> ModelConfig:
    """Keep the matched trunk and add one depth query per residual group."""
    schedule = model.block_schedule
    index = next(i for i, block in enumerate(schedule) if isinstance(block, Loop))
    core = schedule[index]
    widths = core.widths if isinstance(core, Pyramid) else (model.embedding_dim,) * len(core.blocks)
    loop = BlockReads(core.blocks, core.passes, widths, boundaries, carry)
    return replace(model, block_schedule=(*schedule[:index], loop, *schedule[index + 1:]))


def _branches(count: int | tuple[int, ...], mix_after: tuple[int, ...], *, read: bool = False) -> ModelConfig:
    """Compare 512 and 768 total channels, with the shorter 4 × 128 control."""
    group = (('local', 64), ('local', 64), ('local', 128), 'global')
    widths = (128, 64, 32) if isinstance(count, tuple) else (128 if count == 4 else 64)
    core = Parallel(group * (2 if count == 4 else 4), 2, count, widths, mix_after, read)
    return replace(_BASE, embedding_dim=640, num_heads=10, feed_forward_dim=1280,
                   block_schedule=(*_BASE.block_schedule[:3], core, *_BASE.block_schedule[4:]))


def _integrated(count: int) -> ModelConfig:
    """Move the first output block inside the loop instead of adding weights."""
    model = _branches(count, (count,))
    *prelude, core, first, second, last = model.block_schedule
    return replace(model, block_schedule=(*prelude, Integrated(**asdict(core), expansion=first), second, last))


_CONV_HALF = ('convolution', 'convolution', 'convolution', 'global')
_MORE_CONV = _core(_CONV_HALF * 2)
_READ_CONV = _reads(_MORE_CONV, (2, 4, 6, 8))
_FACTORIZED = replace(_READ_CONV, token_embedding_dim=256)
_WIDE = replace(_BASE, embedding_dim=640, num_heads=10, feed_forward_dim=1280,
                block_schedule=('global', 'convolution', Loop(('convolution', 'global') * 2, 2),
                                'convolution', 'global'))
_MIDDLE = Loop(('convolution', 'convolution', 'global') * 2, 2)
_MIDDLE_MODEL = replace(_BASE, embedding_dim=576, num_heads=9, feed_forward_dim=960,
                        block_schedule=(*_BASE.block_schedule[:3], _MIDDLE, *_BASE.block_schedule[4:]))


def _phrase_hierarchy() -> HierarchyConfig:
    """Move four of six shared blocks to the phrase stream after concept injection."""
    config = HierarchyConfig(future_objective='contrastive')
    schedule = config.block_schedule
    phrase = BlockReads(('global',) * 4, passes=2, widths=(512,) * 4,
                        read_after=(2, 4), across_passes=False)
    return replace(config, block_schedule=(
        *schedule[:4], Loop(('global',) * 2, passes=2), schedule[5], phrase, *schedule[6:],
    ))


def _refinement_hierarchy() -> RoutedConfig:
    """Think at both compressed rates before revisiting the full token stream."""
    first, conv, last, down, concept, up, phrase, *output = _phrase_hierarchy().block_schedule
    return RoutedConfig(block_schedule=(
        first, conv, last, down, replace(concept, passes=3), up,
        replace(phrase, passes=3), Loop(tuple(output), passes=2),
    ))


# Preserve the two global reads while changing the ratio of local attention to convolution.
MODELS = {
    'hierarchy': HierarchyConfig(),
    'hierarchy-bow': HierarchyConfig(future_objective='bow'),
    'hierarchy-semantic': HierarchyConfig(future_objective='semantic'),
    'hierarchy-contrastive': HierarchyConfig(future_objective='contrastive'),
    'hierarchy-phrase-read': _phrase_hierarchy(),
    'hierarchy-routed': RoutedConfig(block_schedule=_phrase_hierarchy().block_schedule),
    'hierarchy-refine': _refinement_hierarchy(),
    'hierarchy-copy': CopyHierarchyConfig(block_schedule=_phrase_hierarchy().block_schedule,
                                          future_objective='contrastive'),
    'read-copy': CopyConfig(block_schedule=_reads(_BASE, (2, 4, 6, 8)).block_schedule),
    'control': _BASE,
    'three': _core(_CORE.blocks, 3),
    'pyramid-16': _pyramid(16),
    'pyramid-64': _pyramid(64),
    'deep-64': _pyramid(64, extra_pairs=2),
    'read-base': _reads(_BASE, (2, 4, 6, 8)),
    'read-three': _reads(_core(_CORE.blocks, 3), (2, 4, 6, 8)),
    'read-base-carry': _reads(_BASE, (2, 4, 6, 8), carry=True),
    'read-conv': _READ_CONV,
    'read-relu': replace(_READ_CONV, feed_forward_type='relu', feed_forward_dim=1536),
    'read-local': _reads(_core((*_CONV_HALF, *_CORE.blocks[4:])), (2, 4, 6, 8)),
    'read-conv-memory': _reads(_core((*_CONV_HALF, 'slots', *_CONV_HALF)), (2, 4, 7, 9)),
    'factor-32k': _FACTORIZED,
    'factor-64k': _FACTORIZED,
    'read-wide': _reads(_WIDE, (1, 2, 3, 4)),
    'read-wide-pairs': _reads(_WIDE, (2, 4)),
    'read-16': _reads(_pyramid(16), (3, 6, 8, 11)),
    'read-deep': _reads(_pyramid(64, extra_pairs=2), (5, 8, 11, 14, 19)),
    'read-carry': _reads(_pyramid(64, extra_pairs=2), (5, 8, 11, 14, 19), carry=True),
    'branch-8': _branches(8, (8,)),
    'branch-independent': _branches(8, ()),
    'branch-frequent': _branches(8, (4, 8, 12)),
    'branch-read': _branches(8, (8,), read=True),
    'branch-4': _branches(4, (4,)),
    'branch-integrated': _integrated(8),
    'branch-4-integrated': _integrated(4),
    'branch-12': _branches(12, (8,)),
    'branch-mixed': _branches((2, 4, 8), (8,)),
    'branch-mixed-read': _branches((2, 4, 8), (8,), read=True),
    'hourglass': replace(_BASE, block_schedule=(
        *_BASE.block_schedule[:3],
        Hourglass((*_CORE.blocks, 'convolution', ('local', 128), 'convolution', 'global'),
                  passes=2, bridge_dim=448, core_dim=384),
        *_BASE.block_schedule[4:],
    )),
    'wide-edges': replace(_BASE, embedding_dim=640, num_heads=10, feed_forward_dim=1280,
                          block_schedule=(
                              'global', 'global',
                              Hourglass(_CORE.blocks, passes=2, bridge_dim=512, core_dim=384),
                              'global', 'convolution',
                          )),
    'memory': _core((*_CORE.blocks[:4], 'slots', *_CORE.blocks[4:])),
    'mtp': DraftConfig(),
    'more-conv': _MORE_CONV,
    'middle-depth': _MIDDLE_MODEL,
    'middle-mlp': replace(_MIDDLE_MODEL, feed_forward_dim=1280,
                          block_schedule=('global', 'convolution', _MIDDLE, 'convolution', 'global')),
    'no-conv': replace(_BASE, block_schedule=(
        'global', ('local', 64), 'global',
        Loop((('local', 64),) * 3 + ('global',) + (('local', 128),) * 3 + ('global',), 2),
        ('local', 128), 'global', ('local', 128),
    )),
    'less-conv': _core((('local', 64), ('local', 64), 'convolution', 'global',
                        ('local', 128), ('local', 128), 'convolution', 'global')),
    'wide': _WIDE,
}


def _paths(vocab_size: int = 32768) -> dict:
    """Use isolated 64K packs without changing the production data paths."""
    paths = {k: v for k, v in asdict(PretrainConfig()).items() if k.endswith('_dir') and k != 'run_dir'}
    if vocab_size == 65536:
        root = Path('trained-models/pretrain-packs')
        return {k: root / v.name.replace('-32k-', '-64k-') for k, v in paths.items()}
    if vocab_size != 32768:
        raise ValueError('Expected 32K or 64K Waltzer packs.')
    return paths


def _notify(message: str) -> None:
    """Feed the watchdog on completed updates, not from an independent heartbeat."""
    address = os.getenv('NOTIFY_SOCKET')
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
            channel.sendto(message.encode(), address.replace('@', '\0', 1))


def train(name: str, seed: int, batch: int, until: int, schedule_steps: int | None) -> int:
    """Stop cooperatively at an explicitly requested validation boundary; keep all resume state."""
    variant = name.removesuffix('-timed')
    vocab_size = 65536 if variant == 'factor-64k' else 32768
    # Bound activation memory without changing targets per update.
    microbatch_rows = None
    if variant in {'branch-12', 'branch-mixed', 'branch-mixed-read'}:
        microbatch_rows = 1
    elif variant in {'branch-integrated', 'read-three'}:
        microbatch_rows = 2
    settings = PretrainSettings(model=MODELS[variant], seed=seed, batch_size=batch,
                                eval_batches=60 // batch, pass_conditioning=variant != name,
                                microbatch_rows=microbatch_rows)
    if schedule_steps is not None:
        # Convert a measured time budget to a reproducible schedule, independent of pauses.
        if schedule_steps <= 0 or schedule_steps % settings.eval_interval:
            raise ValueError('Schedule steps must be a positive multiple of the validation interval.')
        tokens = schedule_steps * batch * settings.model.context_length
        settings = replace(settings, pretrain_warmup_tokens=tokens // 50, pretrain_decay_end_tokens=tokens)
        name = f'{name}-decay{schedule_steps}'
    if until <= 0 or until % settings.eval_interval:
        raise ValueError('Choose a positive multiple of the validation interval.')
    directory = ROOT / f'{name}-s{seed}-b{batch}'
    with torch.device('meta'):
        shape = build_model(vocab_size, settings.model, pass_conditioning=settings.pass_conditioning)
        count = sum(p.numel() for p in shape.parameters())
    if count >= 60_000_000 or not any(isinstance(x, Loop) and x.passes >= 2 for x in settings.model.block_schedule):
        raise ValueError('Trials must loop and use fewer than 60M parameters.')
    path = directory / LATEST
    if path.exists():
        saved = torch.load(path, map_location='meta', weights_only=True, mmap=True)
        prior = saved['metadata']['settings']
        if (saved['metadata'].get('pass_conditioning', False) != settings.pass_conditioning
                or saved['metadata']['vocab_size'] != vocab_size
                or any(prior.get(key) != value for key, value in asdict(settings.model).items())):
            raise ValueError('Trial architecture changed; use a separate directory.')
        if saved['progress']['step'] > until:
            raise ValueError('Already past this boundary. Score its saved snapshot instead.')
        if saved['progress']['validated_step'] == until:
            print(f'{directory} already validated through {until}', flush=True)
            return 0

    def worker(report, stop_event, *, log):
        """Use the normal training worker and SQLite reporting, with an explicit research limit."""
        def record(point):
            report(point)
            metrics = getattr(point, 'metrics', {})
            if 'loss' in metrics:
                _notify(f'WATCHDOG=1\nSTATUS={name} {point.step}/{until} loss={metrics["loss"]:.4f} '
                        f'tokens/s={metrics["tokens/s"]:.0f} skips={metrics["overflow skips"]}')
            if point.step >= until and 'validation loss' in metrics:
                stop_event.set()

        run_pretraining(record, stop_event, **_paths(vocab_size), config=settings, run_dir=directory, log=log,
                        sample_prompt=lambda: PretrainConfig().sample_prompt, step_delay=lambda: 0.0)

    return run_headless(worker, directory / 'training.log', history_path=directory / 'pretrain-metrics.sqlite3')


def checkpoint_config(settings: dict) -> ModelConfig:
    """Separate model fields from training settings in a saved trial."""
    cls = DraftConfig if 'draft_weight' in settings else ModelConfig
    if 'future_objective' in settings:
        cls = RoutedConfig if 'ratio_weight' in settings else HierarchyConfig
    if 'copy_dim' in settings:
        cls = CopyHierarchyConfig if 'future_objective' in settings else CopyConfig
    return cls.from_mapping({f.name: settings[f.name] for f in fields(cls) if f.name in settings})


@torch.inference_mode()
def score(path: Path, final: bool) -> None:
    """Evaluate a frozen snapshot, retaining individual paired measurements and samples."""
    start = perf_counter()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    meta = checkpoint['metadata']
    config = checkpoint_config(meta['settings'])
    step = checkpoint['step'] if checkpoint['kind'] == 'best' else checkpoint['progress']['step']
    split = 'final' if final else 'periodic'
    output = path.parent / f'{split}-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    stop = Event()
    bundle = inspect_bundle(**_paths(meta['vocab_size']), stop_event=stop, context_length=config.context_length)
    if (meta['manifest_sha256'], meta['tokenizer_sha256']) != (bundle.manifest_sha256, bundle.tokenizer_sha256):
        raise ValueError('Evaluation needs the identical datasets and tokenizer.')
    splits = bundle.open_training(stop, verify_shards=False)
    timed = meta.get('pass_conditioning', False)
    model = build_model(meta['vocab_size'], config, pass_conditioning=timed).cuda().eval()
    model.load_state_dict(checkpoint['model'])
    eod = bundle.tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    with autocast():
        if isinstance(config, RoutedConfig) and not final:
            # Count only real boundaries in the ordinary paired validation passages.
            lengths = {'phrase': [], 'concept': []}

            def collect(router, inputs, route):
                """Record input and selected lengths without per-batch synchronization."""
                level = 'phrase' if router is model.phrase_router else 'concept'
                lengths[level].append(torch.stack((inputs[1].sum(1), route.valid.sum(1)), dim=1))

            with (model.phrase_router.register_forward_hook(collect),
                  model.concept_router.register_forward_hook(collect)):
                quality = context_quality(model, splits.validation, eod)
            for level, batches in lengths.items():
                counts = torch.cat(batches).float()
                quality[f'{level}_compression'] = (counts[:, 0].sum() / counts[:, 1].sum()).item()
                quality[f'{level}_single_anchor_fraction'] = (counts[:, 1] == 1).float().mean().item()
        else:
            quality = context_quality(model, splits.validation, eod, final=final)
        if isinstance(model, HierarchyModel) and not final:
            # Does the decoder rely on the slow stream, or simply follow the skip?
            for name, bridge in [('concept', model.to_phrase), ('phrase', model.to_token)]:
                with bridge.register_forward_hook(lambda module, args, output: torch.zeros_like(output)):
                    altered = context_quality(model, splits.validation, eod)
                quality[f'{name}_bypass_delta'] = altered['suffix_nll'] - quality['suffix_nll']
        for core in model.modules():
            if isinstance(core, ParallelCore) and not final:
                for label, params in [('exchange', list(core.exchanges.values())),
                                      ('branch_read', [] if core.queries is None else [core.queries])]:
                    if not params:
                        continue
                    saved = [p.clone() for p in params]
                    try:
                        for p in params:
                            p.zero_()
                        altered = context_quality(model, splits.validation, eod)
                    finally:
                        for p, original in zip(params, saved, strict=True):
                            p.copy_(original)
                    quality[f'{label}_disabled_delta'] = altered['suffix_nll'] - quality['suffix_nll']
            if isinstance(core, PyramidCore) and core.read_after and not final:
                # Keep ordinary gates and all blocks, but remove learned depth preferences.
                queries = core.queries.clone()
                core.queries.zero_()
                try:
                    uniform = context_quality(model, splits.validation, eod)
                finally:
                    core.queries.copy_(queries)
                quality['uniform_read_delta'] = uniform['suffix_nll'] - quality['suffix_nll']
            if isinstance(core, PyramidCore) and len(core) % 2:
                # Erase the centre's contribution in both passes, keeping the skip paths intact.
                centre = core[len(core) // 2]
                with centre.register_forward_hook(lambda module, args, output: args[0]):
                    bypass = context_quality(model, splits.validation, eod, final=final)
                quality['centre_bypass_delta'] = bypass['suffix_nll'] - quality['suffix_nll']
    with autocast():
        result = evaluate(model, bundle.tokenizer, final=final)
    result['pass_conditioning'] = timed
    if timed and not final:
        # This evaluator owns its model. Intervene only after all normal samples.
        scales = [block.pass_scale for block in model.modules()
                  if isinstance(block, TransformerBlock) and block.pass_scale is not None]
        for label, factor in [('reversed', -1), ('disabled', 0)]:
            for scale in scales:
                scale.mul_(factor)
            with autocast():
                altered = context_quality(model, splits.validation, eod)
            quality[f'progress_{label}_delta'] = altered['suffix_nll'] - quality['suffix_nll']
    result['passages'] = quality.pop('passages')
    result['summary'].update(quality)
    result.update(step=step, checkpoint=str(path), settings=meta['settings'], manifest=meta['manifest_sha256'],
                  tokenizer=meta['tokenizer_sha256'], seconds=perf_counter()-start)
    content = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    temporary = output.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(content + '\n', encoding='utf-8')
    try:
        os.link(temporary, output)
    finally:
        temporary.unlink()
    print(output, result['summary'], f"{result['seconds']:.1f}s", flush=True)


def main() -> None:
    """Select an explicit research stage, independent of the open-ended CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    fit = actions.add_parser('train')
    timed = [name + '-timed' for name, model in MODELS.items()
             if not any(isinstance(layer, Parallel) for layer in model.block_schedule)]
    fit.add_argument('name', choices=[*MODELS, *timed])
    fit.add_argument('--until-step', type=int, required=True)
    fit.add_argument('--schedule-steps', type=int,
                     help='Use an isolated 2%% warmup/cosine schedule; does not determine when training stops.')
    fit.add_argument('--seed', type=int, choices=(42, 73), default=42)
    fit.add_argument('--batch', type=int, choices=(2, 3), default=3)
    test = actions.add_parser('score')
    test.add_argument('checkpoint', type=Path)
    test.add_argument('--final', action='store_true')
    args = parser.parse_args()
    if args.action == 'score':
        score(args.checkpoint, args.final)
    else:
        raise SystemExit(train(args.name, args.seed, args.batch, args.until_step, args.schedule_steps))


if __name__ == '__main__':
    main()
