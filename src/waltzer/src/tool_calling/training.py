"""Train, validate, checkpoint, and publish fixed previews from the Textual worker."""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from logging import Logger
from math import isfinite
from pathlib import Path
from threading import Event
from time import perf_counter

from model_training.progress import ProgressCallback, TrainingProgress, TrainingStarted
import torch

from shared._checkpoint_io import lock_run
from shared.model import LanguageModel
from shared.pacing import pace
from shared.precision import autocast
from shared.sampling import SAMPLE_INTERVAL

from .batching import BundleManifest, Record, TokenBatcher, open_bundle, read_bundle_manifest
from .checkpoint import CHECKPOINT_NAME, read_checkpoint, restore_checkpoint, save_checkpoint
from .generation import create_preview
from .settings import ADAMW_OPTIONS, ToolSettings
from .tool_base import ToolBase
from .validation import Validation, stage_masks, token_losses


def _stage_metrics(losses, masks, split: str) -> dict[str, float]:
    metrics = {}
    for name, mask in masks.items():
        count = mask.sum().item()
        if count:
            metrics[f"{split} {name} loss"] = losses.masked_fill(~mask, 0).sum().item() / count
    return metrics


def _add_validation_metrics(result, metrics: dict[str, float], log: Logger, step: int) -> None:
    stages, schemas, ((correct, evaluated), (multi_correct, multi_evaluated)) = result
    for stage, (total, count) in stages.items():
        name = "validation loss" if stage == "overall" else f"validation {stage} loss"
        if count:
            metrics[name] = total / count
        log.info("Step %s validation %s: %s (%s targets)", step, stage,
                 f"{total / count:.4f}" if count else "absent", count)
    metrics["greedy tool names correct"] = correct
    metrics["greedy tool names evaluated"] = evaluated
    if evaluated:
        metrics["greedy tool-name accuracy"] = correct / evaluated
    metrics["greedy multi-tool names correct"] = multi_correct
    metrics["greedy multi-tool names evaluated"] = multi_evaluated
    if multi_evaluated:
        metrics["greedy multi-tool name accuracy"] = multi_correct / multi_evaluated
    for schema, (total, count, samples) in sorted(schemas.items()):
        log.info("Step %s validation schema %s: %.4f (%s targets, %s samples)",
                 step, schema, total / count, count, samples)


@contextmanager
def training_session(*, data_dir: Path, run_dir: Path, base_dir: Path, verify_splits: bool = False):
    """Validate the run before the dashboard or headless launcher can write to it."""
    base = ToolBase.load(base_dir)
    settings = ToolSettings()
    base.read_tokenizer()
    manifest = read_bundle_manifest(data_dir, base)
    # The final token in each interaction is a target, not a model input.
    longest_input = max(manifest.splits[name]["max_tokens"] for name in ("train", "validation")) - 1
    if longest_input > base.config.context_length:
        raise ValueError(f"Waltzer Base supports {base.config.context_length} input positions, but "
                         f"the prepared data needs {longest_input}. Run prepare-data with the same "
                         "--base-dir and --output-dir <new-directory>.")
    if run_dir.is_symlink() or (run_dir.exists() and not run_dir.is_dir()):
        raise ValueError(f"Run path {run_dir} is not a real directory. Use another --run-dir.")
    run_dir.mkdir(parents=True, exist_ok=True)
    with lock_run(run_dir):
        path = run_dir / CHECKPOINT_NAME
        state = read_checkpoint(path, base.config, settings, manifest.digest)
        for entry in run_dir.iterdir():
            name = entry.name
            rotation = name.removeprefix("training.log.")
            is_bookkeeping = (
                name in {"training.log", "metrics.sqlite3", "metrics.sqlite3-wal",
                         "metrics.sqlite3-shm", "metrics.sqlite3-journal"}
                or (name.startswith("training.log.") and rotation.isascii()
                    and rotation.isdecimal() and not rotation.startswith("0")
                    and (len(rotation) <= 3 or rotation == "1000"))
            )
            # The dashboard can create bookkeeping before the first training start.
            if ((is_bookkeeping and (entry.is_symlink() or not entry.is_file()))
                    or name.startswith(("pretrain-", "pretrain."))
                    or (state is None and not is_bookkeeping)):
                raise ValueError(f"Run directory contains an incompatible artifact: {entry}. "
                                 "Use another --run-dir.")
        first_start = True

        def take_checkpoint() -> dict | None:
            nonlocal first_start, state
            if first_start:
                checkpoint, state = state, None
                first_start = False
                return checkpoint
            return read_checkpoint(path, base.config, settings, manifest.digest)

        def train(report: ProgressCallback, stop_event: Event, *, log: Logger,
                  step_delay: Callable[[], float]) -> None:
            _run_training(report, stop_event, data_dir, path, base, manifest, settings,
                          take_checkpoint, log, step_delay, verify_splits=verify_splits)

        yield train


def _base_model(base: ToolBase, device: torch.device) -> LanguageModel:
    """Load the unfused FP32 training parameters without random initialization."""
    from safetensors import safe_open

    path = base.directory / "model.safetensors"
    try:
        with safe_open(str(path), framework="pt", device=device.index) as archive:
            keys = archive.keys()
            if ((archive.metadata() or {}).get("weight_format") is not None
                    or any(archive.get_slice(key).get_dtype() != "F32" for key in keys)):
                raise ValueError("Tool training requires an unquantized FP32 Waltzer Base release.")
            with torch.device("meta"):
                model = LanguageModel(base.vocab_size, base.config)
            model.load_state_dict({key: archive.get_tensor(key) for key in keys}, assign=True)
        return model
    except Exception as error:
        raise ValueError(f"Cannot initialize tool training from {path}: {error} "
                         "Pass --base-dir <FP32-release-directory>.") from error


def _run_training(report: ProgressCallback, stop_event: Event, data_dir: Path, path: Path,
                  base: ToolBase, manifest: BundleManifest, settings: ToolSettings,
                  take_checkpoint: Callable[[], dict | None], log: Logger,
                  step_delay: Callable[[], float], *, verify_splits: bool) -> None:
    if stop_event.is_set():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Tool-calling training requires CUDA.")
    device = torch.device("cuda", torch.cuda.current_device())
    log.info("Checking prepared data bundle: %s", data_dir)
    with open_bundle(data_dir, manifest, stop_event, verify_splits=verify_splits) as splits:
        if splits is None or stop_event.is_set():
            return
        _train_bundle(report, stop_event, path, base, manifest, settings, take_checkpoint, log,
                      step_delay, device, *splits)


def _train_bundle(report: ProgressCallback, stop_event: Event, path: Path, base: ToolBase,
                  manifest: BundleManifest, settings: ToolSettings,
                  take_checkpoint: Callable[[], dict | None], log: Logger,
                  step_delay: Callable[[], float], device: torch.device,
                  train_records: Sequence[Record], validation_records: list[Record]) -> None:
    config = base.config
    state = take_checkpoint()
    torch.manual_seed(settings.seed)
    if state is None:
        log.info("Initializing model weights from Waltzer Base: %s", base.directory)
        model = _base_model(base, device)
    else:
        model = LanguageModel(base.vocab_size, config).to(device)
    step = 0 if state is None else state["step"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate_for_update(step + 1), **ADAMW_OPTIONS,
    )
    scaler = torch.amp.GradScaler("cuda")
    batcher = TokenBatcher(train_records, settings.batch_size, settings.seed)
    if state is not None:
        restore_checkpoint(path, state, model, optimizer, scaler, batcher, device)
        del state
    log.info("%s at step %s: %s, FP16 mixed precision, fused AdamW, %s parameters, context %s, "
             "%s train / %s validation rows",
             "Fresh run" if step == 0 else "Resuming", step, device,
             sum(parameter.numel() for parameter in model.parameters()), config.context_length,
             len(train_records), len(validation_records))
    report(TrainingStarted(step))
    tokenizer = manifest.tokenizer
    validation = Validation(validation_records, tokenizer, config, settings, stop_event)
    if step == 0 and not stop_event.is_set():
        result = validation.evaluate(model, device, stop_event, step_delay)
        if result is not None:
            metrics = {}
            _add_validation_metrics(result, metrics, log, step)
            report(TrainingProgress(step, None, metrics))
    _train(report, stop_event, log, path, manifest.digest, config, settings, device,
           model, batcher, tokenizer, optimizer, scaler, validation, step, step_delay)


def _train(report, stop_event, log, path, manifest_digest, config, settings, device, model,
           batcher, tokenizer, optimizer, scaler, validation, start_step, step_delay):
    model.train()
    step = saved_step = reported_step = start_step
    previous_scale = scaler.get_scale()
    overflow_skips = 0
    last_loss = 0.0
    measured_seconds = 0.0
    measured_steps = 0

    def save_latest() -> None:
        nonlocal saved_step
        save_checkpoint(path, model, optimizer, scaler, batcher, config, settings, step,
                        manifest_digest, device)
        saved_step = step
        log.info("Saved checkpoint at step %s: %s", step, path)

    while not stop_event.is_set():
        started = perf_counter()
        inputs, targets = batcher.next_batch(device)
        with autocast():
            logits = model(inputs)
            loss = token_losses(logits, targets, "mean")
        loss_value = loss.item()
        if not isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss before update {step + 1}.")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        # GradScaler lowers its scale when it skips the AdamW update.
        scale = scaler.get_scale()
        if scale <= 0:
            raise FloatingPointError(f"FP16 loss scale underflow before update {step + 1}.")
        skipped = scale < previous_scale
        previous_scale = scale
        del loss, inputs
        if skipped:
            overflow_skips += 1
            log.info("FP16 overflow before update %s; skipped the AdamW update.", step + 1)
            del logits, targets
            continue

        step += 1
        # Keep the next update's rate in the optimizer, including in checkpoints.
        if step < settings.warmup_steps:
            optimizer.param_groups[0]["lr"] = settings.learning_rate_for_update(step + 1)
        last_loss = loss_value
        first = step == start_step + 1
        diagnostics_due = first or step % settings.eval_interval == 0
        preview_due = first or step % SAMPLE_INTERVAL == 0
        checkpoint_due = step % settings.checkpoint_interval == 0
        if diagnostics_due or preview_due or checkpoint_due or stop_event.is_set():
            torch.cuda.synchronize(device)
        measured_seconds += pace(stop_event, step_delay) - started
        measured_steps += 1

        metrics = None
        if diagnostics_due or stop_event.is_set():
            metrics = {"loss": last_loss, "average update ms": 1000 * measured_seconds / measured_steps}
            metrics["overflow skips (this start)"] = overflow_skips
            measured_seconds = 0.0
            measured_steps = 0
            if diagnostics_due and not stop_event.is_set():
                with torch.no_grad(), autocast():
                    losses = token_losses(logits, targets, "none").reshape_as(targets)
                    masks = stage_masks(targets, tokenizer)
                    metrics.update(_stage_metrics(losses, {name: masks[name] for name in ("call", "answer")},
                                                  "training"))
                del losses, masks
        del logits, targets

        if diagnostics_due and not stop_event.is_set():
            result = validation.evaluate(model, device, stop_event, step_delay)
            if result is not None:
                _add_validation_metrics(result, metrics, log, step)
        if checkpoint_due or stop_event.is_set():
            save_latest()
        if metrics is not None:
            report(TrainingProgress(step, None, metrics))
            reported_step = step
        if preview_due and not stop_event.is_set():
            preview = create_preview(model, tokenizer, config, device, step, stop_event,
                                     temperature=settings.sample_temperature)
            if preview is not None and not stop_event.is_set():
                report(TrainingProgress(step, None, {}, preview))

    # An early Stop/Quit may land after an update but outside any checkpoint boundary.
    if step > saved_step:
        save_latest()
    if step > reported_step:
        report(TrainingProgress(step, None, {"loss": last_loss}))
