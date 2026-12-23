"""Run a bounded finalist trial or score a saved checkpoint on CUDA.

uv run --locked python -m pretraining.trial train read-copy --until-step 1000
uv run --locked python -m pretraining.trial score trained-models/waltzer-rd-20261218/read-copy-s42-b2-ctx1024/pretrain-latest.pt
"""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
from threading import Event
from time import perf_counter

import torch

from shared.config import MODELS, Loop, checkpoint_config
from shared.headless import run_headless
from shared.model import LanguageModel, ResidualReadCore
from shared.precision import autocast

from .coherence import evaluate
from .config import PretrainConfig, PretrainSettings
from .context_quality import context_quality
from .pretrain_checkpoint import LATEST
from .pretrain_packs import inspect_bundle
from .pretraining import run_pretraining


ROOT = Path('trained-models/waltzer-rd-20261218')


def _paths() -> dict[str, Path]:
    """Use the same prepared packs as the ordinary trainer."""
    return {k: v for k, v in vars(PretrainConfig()).items() if k.endswith('_dir')}


def _notify(message: str) -> None:
    """Feed the watchdog on completed updates, not from an independent heartbeat."""
    address = os.getenv('NOTIFY_SOCKET')
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
            channel.sendto(message.encode(), address.replace('@', '\0', 1))


def train(name: str, seed: int, batch: int, until: int, schedule_steps: int | None) -> int:
    """Stop cooperatively at an explicitly requested validation boundary; keep all resume state."""
    settings = PretrainSettings(model=MODELS[name], seed=seed, batch_size=batch, eval_batches=60 // batch)
    if schedule_steps is not None:
        # Convert a measured time budget to a reproducible schedule, independent of pauses.
        if schedule_steps <= 0 or schedule_steps % settings.eval_interval:
            raise ValueError('Schedule steps must be a positive multiple of the validation interval.')
        tokens = schedule_steps * batch * settings.model.context_length
        settings = replace(settings, pretrain_warmup_tokens=tokens // 50, pretrain_decay_end_tokens=tokens)
        name = f'{name}-decay{schedule_steps}'
    if until <= 0 or until % settings.eval_interval:
        raise ValueError('Choose a positive multiple of the validation interval.')
    directory = ROOT / f'{name}-s{seed}-b{batch}-ctx{settings.model.context_length}'
    with torch.device('meta'):
        shape = LanguageModel(32768, settings.model)
        count = sum(p.numel() for p in shape.parameters())
    if count >= 60_000_000 or not any(isinstance(x, Loop) and x.passes >= 2 for x in settings.model.block_schedule):
        raise ValueError('Trials must loop and use fewer than 60M parameters.')
    path = directory / LATEST
    if path.exists():
        saved = torch.load(path, map_location='meta', weights_only=True, mmap=True)
        prior = saved['metadata']['settings']
        if saved['metadata']['vocab_size'] != 32768 or checkpoint_config(prior) != settings.model:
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

        run_pretraining(record, stop_event, **_paths(), config=settings, run_dir=directory, log=log,
                        sample_prompt=lambda: PretrainConfig().sample_prompt, step_delay=lambda: 0.0)

    return run_headless(worker, directory / 'training.log', history_path=directory / 'pretrain-metrics.sqlite3')


@torch.inference_mode()
def score(path: Path, final: bool) -> None:
    """Evaluate a frozen snapshot, retaining individual paired measurements and samples."""
    start = perf_counter()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    meta = checkpoint['metadata']
    config = checkpoint_config(meta['settings'])
    if not any(config == replace(model, context_length=config.context_length) for model in MODELS.values()):
        raise ValueError('Trial scoring requires a read-base or read-copy checkpoint.')
    step = checkpoint['step'] if checkpoint['kind'] == 'best' else checkpoint['progress']['step']
    split = 'final' if final else 'periodic'
    output = path.parent / f'{split}-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    stop = Event()
    bundle = inspect_bundle(**_paths(), stop_event=stop, context_length=config.context_length)
    if (meta['manifest_sha256'], meta['tokenizer_sha256']) != (bundle.manifest_sha256, bundle.tokenizer_sha256):
        raise ValueError('Evaluation needs the identical datasets and tokenizer.')
    splits = bundle.open_training(stop, verify_shards=False)
    model = LanguageModel(meta['vocab_size'], config).cuda().eval()
    model.load_state_dict(checkpoint['model'])
    eod = bundle.tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    with autocast():
        quality = context_quality(model, splits.validation, eod, final=final)
        result = evaluate(model, bundle.tokenizer, final=final)
    if not final:
        # Keep the gates and blocks, but remove learned depth preferences after sampling.
        core = next(module for module in model.modules() if isinstance(module, ResidualReadCore))
        core.queries.zero_()
        with autocast():
            uniform = context_quality(model, splits.validation, eod)
        quality['uniform_read_delta'] = uniform['suffix_nll'] - quality['suffix_nll']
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
    fit.add_argument('name', choices=MODELS)
    fit.add_argument('--until-step', type=int, required=True)
    fit.add_argument('--schedule-steps', type=int,
                     help='Use an isolated 2%% warmup/cosine schedule; does not determine when training stops.')
    fit.add_argument('--seed', type=int, choices=(42, 73), default=42)
    fit.add_argument('--batch', type=int, choices=(2, 3), default=2)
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
