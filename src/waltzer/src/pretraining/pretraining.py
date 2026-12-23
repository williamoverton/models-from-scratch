"""Train Waltzer on packed next-token windows."""

from collections.abc import Callable
from dataclasses import asdict
from logging import Logger
from math import cos, isfinite, pi
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Protocol

from model_training.progress import ProgressCallback, TextGenerationPreview, TrainingProgress, TrainingStarted
import numpy as np
import torch

from shared._checkpoint_io import lock_run
from shared.forward_trace import log_forward_failure
from shared.model import LanguageModel
from shared.pacing import VALIDATION_DELAY_SCALE, pace
from shared.precision import autocast, use_bf16
from shared.sampling import SAMPLE_INTERVAL

from .config import PretrainSettings
from .distributed import DistributedBatch, check_devices, distributed_batch
from .generation import create_pretraining_preview
from .loop_telemetry import observe_loops
from .pretrain_citations import WikipediaCitationFilter
from .pretrain_checkpoint import (
    BEST, LATEST, Progress, initialize_weights, make_metadata, read_preview_weights, restore_latest,
    write_best, write_latest,
)
from .pretrain_mix import MIX, MIX_COUNTS, SOURCES, source_batch
from .pretrain_packs import PackedBundle, PackedSplit, ShuffledRows, TrainingSplits, inspect_bundle


class TrainingRounds(Protocol):
    """Synchronize shared weights while keeping the optimizer and progress rank-local."""

    interval: int
    momentum: torch.Tensor

    def initialize(self, model: torch.nn.Module, step: int, momentum: torch.Tensor | None) -> None:
        ...

    def merge(self, step: int) -> None:
        ...


class TrainingStream(Protocol):
    """Grow a remote training pool without changing the source schedule or validation set."""

    manifest_sha256: str

    def start(self, train: dict[str, PackedSplit]) -> bool:
        """Wait for a verified initial sample from every source, or Stop."""
        ...

    def sample(self, source: str, count: int) -> np.ndarray:
        """Draw from the windows currently available for this source."""
        ...


def _learning_rate(config: PretrainSettings, update_tokens: int) -> float:
    """Schedule by committed window positions, independent of citation padding."""
    if config.pretrain_warmup_tokens and update_tokens <= config.pretrain_warmup_tokens:
        return config.pretrain_peak_lr * update_tokens / config.pretrain_warmup_tokens
    if config.pretrain_decay_end_tokens is None:
        return config.pretrain_peak_lr
    if update_tokens >= config.pretrain_decay_end_tokens:
        return config.pretrain_final_lr
    fraction = (update_tokens - config.pretrain_warmup_tokens) / (
        config.pretrain_decay_end_tokens - config.pretrain_warmup_tokens
    )
    return config.pretrain_final_lr + (config.pretrain_peak_lr - config.pretrain_final_lr) * (
        1 + cos(pi * fraction)
    ) / 2


class _TrainingGraph:
    """Replay pretraining forward and backward with stable inputs and gradients."""

    def __init__(self, model: LanguageModel, batch: tuple[torch.Tensor, torch.Tensor],
                 scaler: torch.amp.GradScaler) -> None:
        self.batch = tuple(tensor.clone(memory_format=torch.contiguous_format) for tensor in batch)
        parameters = tuple(model.parameters())

        def forward_backward() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            """Capture the next-token objective and its scaled gradients."""
            with autocast():
                loss = model.loss(*self.batch)
            return loss, torch.autograd.grad(scaler.scale(loss), parameters)

        device = batch[0].device
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        # Initialize CUDA kernels and the loss scale without taking an optimizer step.
        with torch.cuda.stream(stream):
            forward_backward()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss, gradients = forward_backward()
        # Each replay overwrites these buffers; AdamW and GradScaler use them in place.
        for parameter, gradient in zip(parameters, gradients, strict=True):
            parameter.grad = gradient

    def __call__(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Copy a new fixed-shape batch into the captured inputs and replay."""
        for destination, source in zip(self.batch, batch, strict=True):
            destination.copy_(source)
        self.graph.replay()
        return self.loss


@torch.no_grad()
def _validate(model: LanguageModel, validation: dict[str, PackedSplit], config: PretrainSettings,
              device: torch.device, stop_event: Event,
              step_delay: Callable[[], float]) -> tuple[dict[str, float], dict[str, float]] | None:
    """Evaluate fixed, independent held-out samples and weight them like the training mix."""
    model.eval()
    try:
        losses = {}
        loop_samples = []
        for index, source in enumerate(SOURCES):
            split = validation[source]
            sample_size = min(len(split), config.eval_batch_size * config.eval_batches)
            rng = np.random.Generator(np.random.PCG64([config.seed, index, 0, 1]))
            indices = rng.choice(len(split), size=sample_size, replace=False)
            total = 0.0
            for start in range(0, sample_size, config.eval_batch_size):
                if stop_event.is_set():
                    return None
                batch = split.batch(indices[start:start + config.eval_batch_size], device)
                with autocast():
                    if start == 0:
                        with observe_loops(model) as sample:
                            loss = model.loss(*batch, reduction="sum")
                        loop_samples.append(sample)
                    else:
                        loss = model.loss(*batch, reduction="sum")
                    total += loss.item()
                del batch
                # Validation runs only the forward pass, so the full update delay over-throttles it.
                pace(stop_event, step_delay, scale=VALIDATION_DELAY_SCALE)
            if not isfinite(total):
                raise FloatingPointError(f"Non-finite {source} validation loss.")
            losses[source] = total / (sample_size * config.model.context_length)
        # Equal weight per source, with a single host transfer for all loop diagnostics.
        names = loop_samples[0].keys()
        rows = torch.stack([torch.stack([sample[name] for name in names]) for sample in loop_samples])
        return losses, dict(zip(names, rows.mean(dim=0).tolist(), strict=True))
    finally:
        model.train()


def _train(report: ProgressCallback, stop_event: Event, *, log: Logger, run_dir: Path,
           bundle: PackedBundle, splits: TrainingSplits, config: PretrainSettings, device: torch.device,
           model: LanguageModel,
           optimizer: torch.optim.AdamW, scaler: torch.amp.GradScaler, sample_prompt: Callable[[], str],
           init_from: Path | None, generation_request: Event | None, step_delay: Callable[[], float],
           generate_previews: bool, on_checkpoint: Callable[[int], None] | None,
           stream: TrainingStream | None, rounds: TrainingRounds | None, parallel: DistributedBatch | None) -> None:
    """Keep source weights, the update schedule, validation and best record stable across resumes."""
    metadata = make_metadata(config, bundle)
    if rounds is not None:
        metadata["diloco_interval"] = rounds.interval
    latest_path = run_dir / LATEST
    best_path = run_dir / BEST
    if init_from is not None and any(path.exists() or path.is_symlink() for path in (latest_path, best_path)):
        raise ValueError("PretrainConfig.init_from requires a run directory without checkpoints; set it to None to resume.")
    restored = restore_latest(latest_path, metadata, bundle, model, optimizer, scaler, device)

    def save_best(weights_metadata: dict) -> None:
        """Publish fine-tunable weights with their architecture and tokenizer identities."""
        write_best(best_path, weights_metadata, progress, model)
        log.info("Saved best weights at step %s (validation loss %.4f): %s",
                 progress.best_step, progress.best_loss, best_path)

    if restored is None:
        if best_path.exists():
            raise ValueError(f"Best weights exist but {latest_path} is missing; change PretrainConfig.run_dir.")
        progress = Progress()
        momentum = None
        if init_from is not None:
            initialize_weights(init_from, metadata, model, log)
        else:
            log.info("Starting pretraining from scratch.")
    else:
        progress, previous_metadata, momentum = restored
        del restored
        # Latest is published first. If interrupted before publishing best, latest still
        # contains those exact weights until the run is able to continue.
        if progress.best_step and progress.best_step == progress.step:
            if not best_path.exists() or torch.load(
                best_path, map_location="cpu", weights_only=True, mmap=True,
            )["step"] != progress.best_step:
                save_best(previous_metadata)
        log.info("Resuming pretraining at completed update %s.", progress.step)
    merged_step = progress.step
    if rounds is not None:
        rounds.initialize(model, progress.step, momentum)
        del momentum
    report(TrainingStarted(progress.step))
    mix_start_step = metadata["mix_start_step"]
    mix_offsets = metadata["mix_offsets"]

    saved = asdict(progress)

    def checkpoint() -> None:
        """Publish only after reporting through this step, including a retried validation."""
        nonlocal saved
        snapshot = asdict(progress)
        if snapshot == saved:
            return
        write_latest(latest_path, metadata, snapshot, model, optimizer, scaler, device,
                     outer_momentum=rounds.momentum if rounds is not None else None)
        log.info("Saved latest checkpoint at step %s: %s", progress.step, latest_path)
        if progress.best_step != saved["best_step"]:
            save_best(metadata)
        saved = snapshot
        if on_checkpoint is not None:
            on_checkpoint(progress.step)

    tokens_per_step = config.batch_size * config.model.context_length
    citation_filter = WikipediaCitationFilter(bundle.tokenizer)
    log.info("Training mix: %s.", ", ".join(
        f"{source} {100 * count / len(MIX):.1f}%" for source, count in MIX_COUNTS.items()))
    log.info("Filtering numeric citations from Wikipedia training windows; validation is unchanged.")
    log.info("Pretraining runs until stopped; warmup: %s positions, peak LR %g.",
             config.pretrain_warmup_tokens, config.pretrain_peak_lr)
    if config.pretrain_decay_end_tokens is None:
        log.info("Holding peak LR after warmup.")
    else:
        log.info("Decaying to LR %g at %s positions.", config.pretrain_final_lr, config.pretrain_decay_end_tokens)
    initial_delay = step_delay()
    if initial_delay:
        log.info("Pretraining slowdown: %g seconds after each update, %g after each validation batch.",
                 initial_delay, initial_delay * VALIDATION_DELAY_SCALE)

    def merge_if_due() -> bool:
        """Complete a scheduled merge or notify the exchange of a local interruption."""
        nonlocal merged_step
        if rounds is None or progress.step == merged_step:
            return False
        if progress.step - merged_step < rounds.interval and not stop_event.is_set():
            return False
        rounds.merge(progress.step)
        merged_step = progress.step
        return True

    def validate_if_due() -> dict[str, float]:
        """Retry a due validation on resume if Stop interrupted it before completion."""
        step = progress.step
        if step <= max(progress.validated_step, mix_start_step):
            return {}
        if rounds is None:
            if stop_event.is_set() or (step != mix_start_step + 1 and step % config.eval_interval):
                return {}
        elif (not stop_event.is_set() and progress.validated_step > mix_start_step
              and step // config.eval_interval == progress.validated_step // config.eval_interval):
            # Evaluate the first merge crossing each scheduled step.
            return {}
        # A stop delivered with the mean must not interrupt validation of that shared state.
        validation_stop = stop_event if rounds is None else Event()
        result = _validate(model, splits.validation, config, device, validation_stop, step_delay)
        if result is None:
            return {}
        losses, telemetry = result
        weighted = sum(losses[source] * count for source, count in MIX_COUNTS.items()) / len(MIX)
        progress.validated_step = step
        log.info("Step %s validation loss %.4f (%s)", step, weighted,
                 ", ".join(f"{source} {loss:.4f}" for source, loss in losses.items()))
        if telemetry:
            log.info("Step %s loop diagnostics: %s", step,
                     ", ".join(f"{name} {value:.5f}" for name, value in telemetry.items()))
        if progress.best_loss is None or weighted < progress.best_loss:
            progress.best_loss = weighted
            progress.best_step = step
        return {"validation loss": weighted, **{f"validation {name} loss": loss for name, loss in losses.items()},
                **telemetry}

    samplers = {} if stream is not None else {
        source: ShuffledRows(len(splits.train[source]), config.seed, index) for index, source in enumerate(SOURCES)
    }
    first_step = progress.step + 1
    measured_steps = 0
    reported_tokens = progress.completed_tokens
    reported_skips = progress.overflow_skips
    loss_sum = 0.0
    measured_seconds = 0.0
    scale = scaler.get_scale()
    model.train()
    resumed_validation = validate_if_due()
    if resumed_validation:
        report(TrainingProgress(progress.step, None, {
            "completed tokens": progress.completed_tokens, **resumed_validation,
        }))
        checkpoint()

    training_graph = None
    # In DDP the loader stages one host batch; each rank transfers only its own rows to CUDA.
    batch_device = device if parallel is None else torch.device("cpu")
    while not stop_event.is_set():
        started = perf_counter()
        source, batch_index = source_batch(progress.step, mix_start_step, mix_offsets)
        if stream is None:
            rows = samplers[source].take(batch_index * config.batch_size, config.batch_size)
        else:
            rows = stream.sample(source, config.batch_size)
        batch, targets = splits.train[source].counted_batch(
            rows, batch_device, citation_filter if source == "wikipedia" else None,
        )
        learning_rate = _learning_rate(config, (progress.step + 1) * tokens_per_step)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        # A skipped update retries the same rows and learning rate.
        while not stop_event.is_set():
            if parallel is not None:
                loss = parallel.backward(batch, targets, learning_rate)
            else:
                if training_graph is None:
                    training_graph = _TrainingGraph(model, batch, scaler)
                loss = training_graph(batch)
            loss_value = loss.item()
            if not isfinite(loss_value):
                del loss
                log.error("Tracing non-finite loss %s before update %s (%s, rows %s).",
                          loss_value, progress.step + 1, source, rows.tolist())
                # Replay one GPU's worth of rows at a time, before updating the model.
                width = config.batch_size if parallel is None else parallel.local_batch_size
                with torch.no_grad(), autocast():
                    for start in range(0, config.batch_size, width):
                        part = tuple(t[start:start + width].to(device) for t in batch)
                        log_forward_failure(model, lambda: model.loss(*part), log)
                raise FloatingPointError(f"Non-finite pretraining loss before update {progress.step + 1}.")
            scaler.step(optimizer)
            scaler.update()
            del loss
            new_scale = scaler.get_scale()
            if new_scale <= 0 or not isfinite(new_scale):
                raise FloatingPointError(f"Invalid FP16 loss scale before update {progress.step + 1}.")
            skipped = new_scale < scale
            scale = new_scale
            if skipped:
                progress.overflow_skips += 1
                log.info("FP16 overflow before update %s; retrying %s batch.", progress.step + 1, source)
                continue
            progress.step += 1
            progress.completed_tokens += targets
            progress.last_loss = loss_value
            loss_sum += loss_value
            measured_steps += 1
            break
        else:
            break
        del batch
        measured_seconds += pace(stop_event, step_delay) - started
        merged = merge_if_due()
        if rounds is not None and not merged:
            # Signal real local progress without publishing provisional loss or weights.
            if progress.step % config.report_interval == 0:
                report(TrainingProgress(progress.step, None, {"completed tokens": progress.completed_tokens}))
            continue
        validation_metrics = validate_if_due()
        if merged:
            # Different GPUs may select different best steps. Publish latest together.
            interval = config.checkpoint_interval
            save_due = (stop_event.is_set() or bool(validation_metrics)
                        or progress.step // interval > saved["step"] // interval)
        else:
            save_due = (stop_event.is_set() or progress.step % config.checkpoint_interval == 0
                        or progress.best_step == progress.step)
        if (merged or save_due or progress.step == first_step
                or progress.step % config.report_interval == 0 or validation_metrics):
            _report_training(report, log, progress, reported_tokens, learning_rate,
                             measured_steps, loss_sum, measured_seconds, validation_metrics)
            reported_tokens = progress.completed_tokens
            reported_skips = progress.overflow_skips
            measured_steps = 0
            loss_sum = 0.0
            measured_seconds = 0.0
        if save_due:
            checkpoint()
        if stop_event.is_set() or not generate_previews:
            continue
        requested = generation_request is not None and generation_request.is_set()
        if requested:
            generation_request.clear()
        if requested or progress.step == first_step or progress.step % SAMPLE_INTERVAL == 0:
            preview = create_pretraining_preview(
                model, bundle.tokenizer, sample_prompt(), config.model, device, progress.step, stop_event,
                temperature=config.sample_temperature, fresh=requested,
            )
            if preview is not None and not stop_event.is_set():
                report(TrainingProgress(progress.step, None, {}, preview))

    # Stop may also arrive between updates, during a preview or an overflow retry.
    merged = merge_if_due()
    validation_metrics = validate_if_due() if merged else {}
    if measured_steps:
        _report_training(report, log, progress, reported_tokens,
                         _learning_rate(config, progress.step * tokens_per_step),
                         measured_steps, loss_sum, measured_seconds, validation_metrics)
    elif progress.overflow_skips != reported_skips:
        report(TrainingProgress(progress.step, None, {
            "completed tokens": progress.completed_tokens, "overflow skips": progress.overflow_skips,
        }))
    checkpoint()


def _report_training(report: ProgressCallback, log: Logger, progress: Progress, reported_tokens: int,
                     learning_rate: float, measured_steps: int, loss_sum: float, seconds: float,
                     validation_metrics: dict[str, float]) -> None:
    """Average loss and throughput over successful updates since the last report."""
    mean_loss = loss_sum / measured_steps
    tokens_per_second = (progress.completed_tokens - reported_tokens) / seconds
    log.info("Step %s loss %.4f, LR %g, %.0f tokens/s",
             progress.step, mean_loss, learning_rate, tokens_per_second)
    report(TrainingProgress(progress.step, None, {
        "loss": mean_loss, "tokens/s": tokens_per_second,
        "completed tokens": progress.completed_tokens, "overflow skips": progress.overflow_skips,
        "learning rate": learning_rate,
        **validation_metrics,
    }))


def generate_pretraining_example(prompt: str, *, data_dir: Path, fineweb_dir: Path, arxiv_dir: Path,
                                 youtube_dir: Path, primeintellect_math_dir: Path, swallow_math_dir: Path,
                                 fineweb_edu_dir: Path, run_dir: Path,
                                 config: PretrainSettings = PretrainSettings()) -> TextGenerationPreview:
    """Sample from the latest committed pretraining weights without changing the run."""
    path = run_dir / LATEST
    if not path.is_file():
        raise ValueError(f"No pretraining checkpoint at {path}. Start training first.")
    if not torch.cuda.is_available():
        raise RuntimeError("Waltzer generation requires CUDA.")
    device = torch.device("cuda", torch.cuda.current_device())
    stop = Event()
    bundle = inspect_bundle(data_dir, fineweb_dir, arxiv_dir, youtube_dir, primeintellect_math_dir,
                            swallow_math_dir, fineweb_edu_dir, stop, context_length=config.model.context_length)
    assert bundle is not None  # This display-only operation has no stop request.
    weights, step = read_preview_weights(path, bundle, config.model)
    model = LanguageModel(bundle.tokenizer.vocab_size, config.model).to(device)
    model.load_state_dict(weights, strict=True)
    del weights
    preview = create_pretraining_preview(
        model, bundle.tokenizer, prompt, config.model, device, step, stop,
        temperature=config.sample_temperature, fresh=True,
    )
    assert preview is not None
    return preview


def run_pretraining(report: ProgressCallback, stop_event: Event, *, data_dir: Path, fineweb_dir: Path,
                    arxiv_dir: Path, youtube_dir: Path, primeintellect_math_dir: Path, swallow_math_dir: Path,
                    fineweb_edu_dir: Path, run_dir: Path, log: Logger,
                    sample_prompt: Callable[[], str], step_delay: Callable[[], float],
                    verify_shards: bool = False, init_from: Path | None = None,
                    generation_request: Event | None = None,
                    config: PretrainSettings = PretrainSettings(), generate_previews: bool = True,
                    on_checkpoint: Callable[[int], None] | None = None,
                    stream: TrainingStream | None = None, rounds: TrainingRounds | None = None,
                    gpus: int = 1) -> None:
    """Run until stopped; notify synchronously after metrics and checkpoint files are complete."""
    initial_delay = step_delay()
    if not isfinite(initial_delay) or initial_delay < 0:
        raise ValueError("PretrainConfig.step_delay_seconds must be finite and nonnegative.")
    if stop_event.is_set():
        return
    if rounds is not None and gpus != 1:
        raise ValueError("Fleet replicas and single-host synchronized training are separate launch modes.")
    if not torch.cuda.is_available():
        raise RuntimeError("Waltzer pretraining requires CUDA.")
    check_devices(gpus, config.batch_size)
    device = torch.device("cuda", 0 if gpus > 1 else torch.cuda.current_device())
    with lock_run(run_dir), torch.cuda.device(device):
        log.info("Opening pretraining data: %s, %s, %s, %s, %s, %s and %s (full shard verification %s)",
                 data_dir, fineweb_dir, arxiv_dir, youtube_dir, primeintellect_math_dir, swallow_math_dir,
                 fineweb_edu_dir, "on" if verify_shards else "off")
        bundle = inspect_bundle(data_dir, fineweb_dir, arxiv_dir, youtube_dir, primeintellect_math_dir,
                                swallow_math_dir, fineweb_edu_dir, stop_event,
                                context_length=config.model.context_length,
                                stream_manifest=stream.manifest_sha256 if stream is not None else None)
        if bundle is None or stop_event.is_set():
            return
        splits = bundle.open_training(stop_event, verify_shards=verify_shards)
        if splits is None or stop_event.is_set():
            return
        if stream is not None and not stream.start(splits.train):
            return
        torch.manual_seed(config.seed)
        model = LanguageModel(bundle.tokenizer.vocab_size, config.model).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.pretrain_peak_lr, fused=True)
        bf16 = use_bf16()
        scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
        log.info("%s, CUDA Graph %s autocast, fused AdamW, %s parameters, context %s, "
                 "global batch %s (%s GPUs × %s rows)",
                 "DDP/NCCL" if gpus > 1 else device, "BF16" if bf16 else "FP16",
                 sum(parameter.numel() for parameter in model.parameters()), config.model.context_length,
                 config.batch_size, gpus, config.batch_size // gpus)
        with distributed_batch(gpus, model, config, bundle.tokenizer.vocab_size, run_dir / LATEST) as parallel:
            _train(report, stop_event, log=log, run_dir=run_dir, bundle=bundle, splits=splits, config=config,
                   device=device, model=model, optimizer=optimizer, scaler=scaler, sample_prompt=sample_prompt,
                   init_from=init_from, generation_request=generation_request, step_delay=step_delay,
                   generate_previews=generate_previews, on_checkpoint=on_checkpoint, stream=stream, rounds=rounds,
                   parallel=parallel)
