"""Train the tool-calling architecture on packed next-token windows."""

from collections.abc import Callable
from dataclasses import asdict
from logging import Logger
from math import cos, isfinite, pi
from pathlib import Path
from threading import Event
from time import perf_counter

from model_training.progress import ProgressCallback, TextGenerationPreview, TrainingProgress, TrainingStarted
import numpy as np
import torch
from torch.nn import functional as F

from shared._checkpoint_io import lock_run
from shared.forward_trace import log_forward_failure
from shared.model import LanguageModel
from shared.pacing import VALIDATION_DELAY_SCALE, pace
from shared.precision import autocast
from shared.sampling import SAMPLE_INTERVAL

from .config import PretrainSettings
from .copy_head import CopyOutput
from .draft import DraftModel, auxiliary_loss, build_model
from .generation import create_pretraining_preview
from .hierarchy import HierarchyModel
from .loop_telemetry import observe_loops
from .pretrain_citations import WikipediaCitationFilter
from .pretrain_checkpoint import (
    BEST, LATEST, Progress, initialize_weights, make_metadata, read_preview_weights, restore_latest,
    write_best, write_latest,
)
from .pretrain_mix import MIX, MIX_COUNTS, SOURCES, source_batch
from .pretrain_packs import IGNORE_TARGET, PackedBundle, PackedSplit, ShuffledRows, TrainingSplits, inspect_bundle


def _learning_rate(config: PretrainSettings, update_tokens: int) -> float:
    """Compute the rate for an update ending at this many committed target tokens."""
    if update_tokens <= config.pretrain_warmup_tokens:
        return config.pretrain_peak_lr * update_tokens / config.pretrain_warmup_tokens
    if update_tokens >= config.pretrain_decay_end_tokens:
        return config.pretrain_final_lr
    fraction = (update_tokens - config.pretrain_warmup_tokens) / (
        config.pretrain_decay_end_tokens - config.pretrain_warmup_tokens
    )
    return config.pretrain_final_lr + (config.pretrain_peak_lr - config.pretrain_final_lr) * (
        1 + cos(pi * fraction)
    ) / 2


def _loss(model: LanguageModel, batch: tuple[torch.Tensor, torch.Tensor],
          reduction: str) -> torch.Tensor:
    """Score shifted targets, excluding padding after removed citations."""
    inputs, targets = batch
    if isinstance(model, CopyOutput):
        return model.copy_loss(inputs, model.hidden(inputs), targets, reduction)
    if reduction == "sum":
        # Keep full causal context, but limit the FP32 softmax workspace while
        # the CUDA training graph and optimizer are still resident.
        hidden = model.hidden(inputs).flatten(0, 1)
        chunks = zip(hidden.split(400), targets.flatten().split(400), strict=True)
        return sum(F.cross_entropy(model.logits(x), y, ignore_index=IGNORE_TARGET, reduction="sum")
                   for x, y in chunks)
    return F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(),
                           ignore_index=IGNORE_TARGET, reduction=reduction)


class _TrainingGraph:
    """Replay pretraining forward and backward with stable inputs and gradients."""

    def __init__(self, model: LanguageModel, batch: tuple[torch.Tensor, torch.Tensor],
                 scaler: torch.amp.GradScaler, *, eod: int, microbatch_rows: int | None = None) -> None:
        self.batch = tuple(tensor.contiguous().clone() for tensor in batch)
        parameters = tuple(model.parameters())
        future = isinstance(model, HierarchyModel) and model.future is not None

        def accumulated() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            """Backpropagate each slice separately, weighting targets rather than slices."""
            inputs, targets = self.batch
            count = (targets != IGNORE_TARGET).sum()
            total = inputs.new_zeros((), dtype=torch.float32)
            gradients = None
            for xs, ys in zip(inputs.split(microbatch_rows), targets.split(microbatch_rows), strict=True):
                with autocast():
                    loss = F.cross_entropy(model(xs).flatten(0, 1), ys.flatten(),
                                           ignore_index=IGNORE_TARGET, reduction="sum") / count
                part = torch.autograd.grad(scaler.scale(loss), parameters)
                if gradients is None:
                    gradients = part
                else:
                    torch._foreach_add_(gradients, part)
                total.add_(loss.detach())
            return total, gradients

        def forward_backward() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            if microbatch_rows is not None and microbatch_rows < self.batch[0].size(0):
                if future or isinstance(model, DraftModel):
                    raise ValueError("Microbatching supports next-token loss only.")
                return accumulated()
            with autocast():
                if future or isinstance(model, DraftModel):
                    inputs, targets = self.batch
                    if future:
                        hidden, auxiliary = model.supervised(inputs, targets, eod)
                    else:
                        hidden = model.hidden(inputs)
                        auxiliary = model.draft_weight * auxiliary_loss(model, hidden, targets)
                    if isinstance(model, CopyOutput):
                        loss = model.copy_loss(inputs, hidden, targets, 'mean')
                    else:
                        loss = F.cross_entropy(model.logits(hidden).flatten(0, 1), targets.flatten(),
                                               ignore_index=IGNORE_TARGET)
                    objective = loss + auxiliary
                else:
                    objective = loss = _loss(model, self.batch, "mean")
            # Report plain next-token loss even when optimizing a joint objective.
            return loss, torch.autograd.grad(scaler.scale(objective), parameters)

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
            sample_size = min(len(split), config.batch_size * config.eval_batches)
            rng = np.random.Generator(np.random.PCG64([config.seed, index, 0, 1]))
            indices = rng.choice(len(split), size=sample_size, replace=False)
            total = 0.0
            for start in range(0, sample_size, config.batch_size):
                if stop_event.is_set():
                    return None
                batch = split.batch(indices[start:start + config.batch_size], device)
                with autocast():
                    if start == 0:
                        with observe_loops(model) as sample:
                            loss = _loss(model, batch, "sum")
                        loop_samples.append(sample)
                    else:
                        loss = _loss(model, batch, "sum")
                    total += loss.item()
                del batch
                # Validation runs only the forward pass, so the full update delay over-throttles it.
                pace(stop_event, step_delay, scale=VALIDATION_DELAY_SCALE)
            if not isfinite(total):
                raise FloatingPointError(f"Non-finite {source} validation loss.")
            losses[source] = total / (sample_size * config.model.context_length)
        # Equal weight per source, with a single host transfer for all loop diagnostics.
        names = loop_samples[0].keys()
        if not names:
            return losses, {}
        rows = torch.stack([torch.stack([sample[name] for name in names]) for sample in loop_samples])
        return losses, dict(zip(names, rows.mean(dim=0).tolist(), strict=True))
    finally:
        model.train()


def _train(report: ProgressCallback, stop_event: Event, *, log: Logger, run_dir: Path,
           bundle: PackedBundle, splits: TrainingSplits, config: PretrainSettings, device: torch.device,
           model: LanguageModel,
           optimizer: torch.optim.AdamW, scaler: torch.amp.GradScaler, sample_prompt: Callable[[], str],
           init_from: Path | None, generation_request: Event | None, step_delay: Callable[[], float]) -> None:
    """Keep the mix, data cursors, validation cadence, and best record stable across resumes."""
    metadata = make_metadata(config, bundle)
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
        if init_from is not None:
            initialize_weights(init_from, metadata, model, log)
        else:
            log.info("Starting pretraining from scratch.")
    else:
        progress, previous_metadata = restored
        # Latest is published first. If interrupted before publishing best, latest still
        # contains those exact weights until the run is able to continue.
        if progress.best_step and progress.best_step == progress.step:
            save_best(previous_metadata)
        log.info("Resuming pretraining at completed update %s.", progress.step)
    report(TrainingStarted(progress.step))
    mix_start_step = metadata["mix_start_step"]
    mix_offsets = metadata["mix_offsets"]

    saved = asdict(progress)

    def save_latest() -> None:
        """Commit model, optimizer, scaler, RNGs, and derived cursor inputs together."""
        nonlocal saved
        saved = asdict(progress)
        write_latest(latest_path, metadata, saved, model, optimizer, scaler, device)
        log.info("Saved latest checkpoint at step %s: %s", progress.step, latest_path)

    tokens_per_step = config.batch_size * config.model.context_length
    citation_filter = WikipediaCitationFilter(bundle.tokenizer)
    log.info("Training mix: %s.", ", ".join(
        f"{source} {100 * count / len(MIX):.1f}%" for source, count in MIX_COUNTS.items()))
    log.info("Filtering numeric citations from Wikipedia training windows; validation is unchanged.")
    log.info("Pretraining runs until stopped; warmup: %s tokens, peak LR %g, floor %g from %s tokens.",
             config.pretrain_warmup_tokens, config.pretrain_peak_lr, config.pretrain_final_lr,
             config.pretrain_decay_end_tokens)
    initial_delay = step_delay()
    if initial_delay:
        log.info("Pretraining slowdown: %g seconds after each update, %g after each validation batch.",
                 initial_delay, initial_delay * _VALIDATION_DELAY_SCALE)

    def validate_if_due() -> dict[str, float]:
        """Retry a due validation on resume if Stop interrupted it before completion."""
        step = progress.step
        if (step <= max(progress.validated_step, mix_start_step)
                or (step != mix_start_step + 1 and step % config.eval_interval)
                or stop_event.is_set()):
            return {}
        result = _validate(model, splits.validation, config, device, stop_event, step_delay)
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
            save_latest()
            save_best(metadata)
        return {"validation loss": weighted, **{f"validation {name} loss": loss for name, loss in losses.items()},
                **telemetry}

    samplers = {source: ShuffledRows(len(splits.train[source]), config.seed, index)
                for index, source in enumerate(SOURCES)}
    first_step = progress.step + 1
    measured_steps = 0
    loss_sum = 0.0
    measured_seconds = 0.0
    scale = scaler.get_scale()
    model.train()
    resumed_validation = validate_if_due()
    if resumed_validation:
        report(TrainingProgress(progress.step, None, resumed_validation))
    validation_metrics = {}
    training_graph = None
    while not stop_event.is_set():
        started = perf_counter()
        source, batch_index = source_batch(progress.step, mix_start_step, mix_offsets)
        cursor = batch_index * config.batch_size
        rows = samplers[source].take(cursor, config.batch_size)
        batch = splits.train[source].batch(rows, device, citation_filter if source == "wikipedia" else None)
        learning_rate = _learning_rate(config, (progress.step + 1) * tokens_per_step)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        # A skipped update retries the same rows and learning rate.
        while not stop_event.is_set():
            if training_graph is None:
                training_graph = _TrainingGraph(model, batch, scaler, microbatch_rows=config.microbatch_rows,
                                                eod=bundle.tokenizer.control_token_ids["<END_OF_DOCUMENT>"])
            loss = training_graph(batch)
            loss_value = loss.item()
            if not isfinite(loss_value):
                del loss
                log.error("Tracing non-finite loss %s before update %s (%s, rows %s).",
                          loss_value, progress.step + 1, source, rows.tolist())
                with autocast():
                    log_forward_failure(model, lambda: _loss(model, batch, "mean"), log)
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
            progress.last_loss = loss_value
            loss_sum += loss_value
            measured_steps += 1
            break
        else:
            break
        del batch
        measured_seconds += pace(stop_event, step_delay) - started
        validation_metrics = validate_if_due()
        stopping = stop_event.is_set()
        if (stopping or progress.step % config.checkpoint_interval == 0) and progress.step != saved["step"]:
            save_latest()
        if progress.step == first_step or progress.step % config.report_interval == 0 or validation_metrics or stopping:
            _report_training(report, log, progress, tokens_per_step, learning_rate,
                             measured_steps, loss_sum, measured_seconds, validation_metrics)
            measured_steps = 0
            loss_sum = 0.0
            measured_seconds = 0.0
        if stopping:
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

    if asdict(progress) != saved:
        save_latest()
    if measured_steps:
        _report_training(report, log, progress, tokens_per_step,
                         _learning_rate(config, progress.step * tokens_per_step),
                         measured_steps, loss_sum, measured_seconds, validation_metrics)


def _report_training(report: ProgressCallback, log: Logger, progress: Progress, tokens_per_step: int,
                     learning_rate: float, measured_steps: int, loss_sum: float, seconds: float,
                     validation_metrics: dict[str, float]) -> None:
    """Average loss and throughput over successful updates since the last report."""
    mean_loss = loss_sum / measured_steps
    tokens_per_second = measured_steps * tokens_per_step / seconds
    log.info("Step %s loss %.4f, LR %g, %.0f tokens/s",
             progress.step, mean_loss, learning_rate, tokens_per_second)
    report(TrainingProgress(progress.step, None, {
        "loss": mean_loss, "tokens/s": tokens_per_second,
        "completed tokens": progress.step * tokens_per_step, "overflow skips": progress.overflow_skips,
        "learning rate": learning_rate,
        **validation_metrics,
    }))


def generate_pretraining_example(prompt: str, *, data_dir: Path, fineweb_dir: Path, arxiv_dir: Path,
                                 youtube_dir: Path, primeintellect_math_dir: Path, swallow_math_dir: Path,
                                 fineweb_edu_dir: Path, run_dir: Path) -> TextGenerationPreview:
    """Sample from the latest committed pretraining weights without changing the run."""
    path = run_dir / LATEST
    if not path.is_file():
        raise ValueError(f"No pretraining checkpoint at {path}. Start training first.")
    if not torch.cuda.is_available():
        raise RuntimeError("Tool-calling generation requires CUDA.")
    device = torch.device("cuda", torch.cuda.current_device())
    stop = Event()
    config = PretrainSettings()
    bundle = inspect_bundle(data_dir, fineweb_dir, arxiv_dir, youtube_dir, primeintellect_math_dir,
                            swallow_math_dir, fineweb_edu_dir, stop, context_length=config.model.context_length)
    assert bundle is not None  # This display-only operation has no stop request.
    weights, step = read_preview_weights(path, bundle)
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
                    config: PretrainSettings = PretrainSettings()) -> None:
    """Run resumable CUDA Graph FP16/fused AdamW pretraining until stopped."""
    initial_delay = step_delay()
    if not isfinite(initial_delay) or initial_delay < 0:
        raise ValueError("PretrainConfig.step_delay_seconds must be finite and nonnegative.")
    if stop_event.is_set():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Tool-calling pretraining requires CUDA.")
    device = torch.device("cuda", torch.cuda.current_device())
    with lock_run(run_dir):
        log.info("Opening pretraining data: %s, %s, %s, %s, %s, %s and %s (full shard verification %s)",
                 data_dir, fineweb_dir, arxiv_dir, youtube_dir, primeintellect_math_dir, swallow_math_dir,
                 fineweb_edu_dir, "on" if verify_shards else "off")
        bundle = inspect_bundle(data_dir, fineweb_dir, arxiv_dir, youtube_dir, primeintellect_math_dir,
                                swallow_math_dir, fineweb_edu_dir, stop_event,
                                context_length=config.model.context_length)
        if bundle is None or stop_event.is_set():
            return
        splits = bundle.open_training(stop_event, verify_shards=verify_shards)
        if splits is None or stop_event.is_set():
            return
        torch.manual_seed(config.seed)
        model = build_model(bundle.tokenizer.vocab_size, config.model,
                            pass_conditioning=config.pass_conditioning).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.pretrain_peak_lr, fused=True)
        scaler = torch.amp.GradScaler("cuda")
        log.info("%s, CUDA Graph FP16 autocast, fused AdamW, %s parameters, context %s, batch size %s",
                 device, sum(parameter.numel() for parameter in model.parameters()), config.model.context_length,
                 config.batch_size)
        _train(report, stop_event, log=log, run_dir=run_dir, bundle=bundle, splits=splits, config=config,
               device=device, model=model, optimizer=optimizer, scaler=scaler, sample_prompt=sample_prompt,
               init_from=init_from, generation_request=generation_request, step_delay=step_delay)
