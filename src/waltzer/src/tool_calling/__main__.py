"""Prepare local text or tool-call data and train the model in Textual."""

import argparse
import os
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Event

from .data_generation import DEFAULT_SEED
from .prepare_data import prepare_data
from .tool_base import DEFAULT_BASE_DIR


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative_seconds(value: str) -> float:
    """Parse a finite delay in seconds; zero disables pacing."""
    seconds = float(value)
    if not isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number of seconds")
    return seconds


def main() -> None:
    """Dispatch preparation separately from the CUDA-first dashboard worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-data", help="Build a fresh prepared bundle offline.")
    prepare.add_argument("--output-dir", type=Path, required=True, help="New directory for the bundle.")
    prepare.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR,
                         help=f"FP32 Waltzer Base release directory (default: {DEFAULT_BASE_DIR}).")
    prepare.add_argument("--context-length", type=_positive_int,
                         help="Maximum encoded row length (default: Base context + final target).")
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED,
                         help=f"Corpus generation seed (default: {DEFAULT_SEED}).")

    prepare_text = commands.add_parser("prepare-pretrain", help="Pack local corpora for next-token pretraining.")
    prepare_text.add_argument("--wikipedia", type=Path, required=True, help="Local Wikipedia ZIM or article Parquet.")
    prepare_text.add_argument("--qa", type=Path, required=True, help="Stack Exchange JSONL, gzip file, or shard directory.")
    prepare_text.add_argument("--tokenizer", type=Path, required=True, help="Saved tokenizer with tool protocol IDs.")
    prepare_text.add_argument("--output-dir", type=Path, required=True, help="New directory for the bundle.")
    prepare_text.add_argument("--context-length", type=_positive_int, default=1024)
    prepare_text.add_argument("--windows-per-source", type=_positive_int,
                              help="Cap training windows per source; omit to prepare all data.")
    prepare_text.add_argument("--workers", type=_positive_int,
                              default=getattr(os, "process_cpu_count", os.cpu_count)() or 1,
                              help="CPU worker processes (default: all available logical CPUs).")

    train = commands.add_parser("train", help="Open the dashboard, then press S to start or resume.")
    train.add_argument("--data-dir", type=Path, required=True, help="Directory from prepare-data.")
    train.add_argument("--run-dir", type=Path, required=True,
                       help="Directory for checkpoint.pt, training.log, and metrics.sqlite3.")
    train.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR,
                       help=f"FP32 Waltzer Base release directory (default: {DEFAULT_BASE_DIR}).")
    train.add_argument("--verify-splits", action="store_true",
                       help="Verify both Parquet SHA-256 digests before each start or resume.")

    train.add_argument("--headless", action="store_true",
                       help="Start immediately without the dashboard; SIGINT or SIGTERM saves and stops.")
    train.add_argument("--step-delay", type=_nonnegative_seconds, default=0.0, metavar="SECONDS",
                       help="Initial delay after each completed update (default: 0).")
    commands.add_parser("pretrain", help="Run text pretraining using settings in config.py.")
    args = parser.parse_args()

    if args.command == "prepare-data":
        try:
            manifest = prepare_data(args.output_dir, base_dir=args.base_dir,
                                    context_length=args.context_length, seed=args.seed)
        except (OSError, ValueError) as error:
            prepare.error(str(error))
        counts = ", ".join(f"{name}: {split['records']:,} rows" for name, split in manifest["splits"].items())
        print(f"Prepared {args.output_dir} ({counts}; context length: {manifest['context_length']}).")
        return

    if args.command == "prepare-pretrain":
        from pretraining.pretrain_data import prepare_pretraining

        try:
            manifest = prepare_pretraining(args.output_dir, tokenizer_path=args.tokenizer,
                                           wikipedia=args.wikipedia, qa=args.qa,
                                           context_length=args.context_length,
                                           windows_per_source=args.windows_per_source,
                                           workers=args.workers)
        except (OSError, ValueError, RuntimeError) as error:
            prepare_text.error(str(error))
        counts = ", ".join(f"{name}: {sum(shard['rows'] for shard in splits['train']):,} train windows"
                           for name, splits in manifest["sources"].items())
        print(f"Prepared {args.output_dir} ({counts}; context length: {manifest['context_length']}).")
        return

    if args.command == "train":
        from .training import training_session

        try:
            with training_session(data_dir=args.data_dir, run_dir=args.run_dir, base_dir=args.base_dir,
                                  verify_splits=args.verify_splits) as worker:
                status = _run_training(args, train=worker)
        except (OSError, RuntimeError, ValueError) as error:
            train.error(str(error))
        raise SystemExit(status)

    raise SystemExit(_run_training(args))


def _run_training(args: argparse.Namespace, *, train=None) -> int:
    """Send the same training worker to the dashboard or the headless runner."""
    generation_request = None
    generate_text = None
    generation_prompt = ""
    if args.command == "pretrain":
        from pretraining.config import PretrainConfig
        from pretraining.pretraining import generate_pretraining_example, run_pretraining

        launch = PretrainConfig()
        if not launch.sample_prompt.strip():
            raise SystemExit("PretrainConfig.sample_prompt must contain non-whitespace text.")
        run_dir = launch.run_dir
        history_path = run_dir / "pretrain-metrics.sqlite3"
        headless = launch.headless
        generation_prompt = launch.sample_prompt
        step_delay_seconds = launch.step_delay_seconds
        train = partial(run_pretraining, data_dir=launch.data_dir, fineweb_dir=launch.fineweb_dir,
                        arxiv_dir=launch.arxiv_dir, youtube_dir=launch.youtube_dir,
                        primeintellect_math_dir=launch.primeintellect_math_dir,
                        swallow_math_dir=launch.swallow_math_dir, fineweb_edu_dir=launch.fineweb_edu_dir,
                        run_dir=run_dir,
                        sample_prompt=lambda: generation_prompt,
                        verify_shards=launch.verify_shards, init_from=launch.init_from)
        title = "Language Pretraining"
        if not headless:
            generation_request = Event()
            generate_text = partial(generate_pretraining_example, data_dir=launch.data_dir,
                                    fineweb_dir=launch.fineweb_dir, arxiv_dir=launch.arxiv_dir,
                                    youtube_dir=launch.youtube_dir,
                                    primeintellect_math_dir=launch.primeintellect_math_dir,
                                    swallow_math_dir=launch.swallow_math_dir, fineweb_edu_dir=launch.fineweb_edu_dir,
                                    run_dir=run_dir)
    else:
        run_dir = args.run_dir
        history_path = run_dir / "metrics.sqlite3"
        headless = args.headless
        step_delay_seconds = args.step_delay
        title = "Tool Calling"

    log_path = run_dir / "training.log"
    if headless:
        from shared.headless import run_headless

        return run_headless(partial(train, step_delay=lambda: step_delay_seconds),
                            log_path, history_path=history_path)

    from model_training.app import TrainingApp

    def dashboard_train(report, stop_event):
        if generation_request is not None:
            train(report, stop_event, log=app.file_logger, sample_prompt=lambda: app.generation_prompt,
                  generation_request=generation_request, step_delay=lambda: app.step_delay_seconds)
            return
        train(report, stop_event, log=app.file_logger, step_delay=lambda: app.step_delay_seconds)

    app = TrainingApp(dashboard_train, title=title, preview_mode="text", log_path=log_path,
                      history_path=history_path,
                      generation_request=generation_request, generate_text=generate_text,
                      generation_prompt=generation_prompt, step_delay_seconds=step_delay_seconds)
    app.run()
    return 0


if __name__ == "__main__":
    main()
