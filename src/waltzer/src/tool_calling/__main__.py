"""Prepare local text or tool-call data and train the model in Textual."""

import argparse
import os
from functools import partial
from pathlib import Path
from threading import Event

from .config import ToolConfig
from .data_generation import DEFAULT_SEED
from .prepare_data import prepare_data
from .tool_base import DEFAULT_BASE_DIR


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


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
    prepare_qa = commands.add_parser("prepare-qa", help="Build a direct-answer supplement from Stack Exchange.")
    prepare_qa.add_argument("--qa", type=Path, required=True, help="Stack Exchange JSONL, gzip file, or shard directory.")
    prepare_qa.add_argument("--output-dir", type=Path, required=True, help="New directory for the supplement.")
    prepare_qa.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR,
                            help=f"FP32 Waltzer Base release directory (default: {DEFAULT_BASE_DIR}).")
    prepare_qa.add_argument("--seed", type=int, default=DEFAULT_SEED,
                            help=f"Tool presentation seed (default: {DEFAULT_SEED}).")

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

    train = commands.add_parser("train", help="Run post-training using settings in tool_calling/config.py.")
    commands.add_parser("pretrain", help="Run text pretraining using settings in config.py.")
    args = parser.parse_args()

    if args.command in ("prepare-data", "prepare-qa"):
        is_qa = args.command == "prepare-qa"
        try:
            manifest = prepare_data(args.output_dir, base_dir=args.base_dir, seed=args.seed,
                                    qa=args.qa if is_qa else None,
                                    context_length=None if is_qa else args.context_length)
        except (OSError, ValueError) as error:
            (prepare_qa if is_qa else prepare).error(str(error))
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

    # Set the allocator before either CUDA training worker imports PyTorch.
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    if args.command == "train":
        from .training import training_session

        try:
            config = ToolConfig()
            with training_session(data_dir=config.data_dir, run_dir=config.run_dir, base_dir=config.base_dir,
                                  qa_dir=config.qa_dir) as worker:
                status = _run_training(tool_config=config, train=worker)
        except (OSError, RuntimeError, ValueError) as error:
            train.error(str(error))
        raise SystemExit(status)

    raise SystemExit(_run_training())


def _run_training(*, tool_config: ToolConfig | None = None, train=None) -> int:
    """Send the same training worker to the dashboard or the headless runner."""
    generation_request = None
    generate_text = None
    generation_prompt = ""
    if tool_config is None:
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
        run_dir = tool_config.run_dir
        history_path = run_dir / "metrics.sqlite3"
        headless = tool_config.headless
        step_delay_seconds = tool_config.step_delay_seconds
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
