"""Control Waltzer training on one interruptible or on-demand Vast.ai GPU."""

import argparse
import math
from pathlib import Path
import re
import subprocess

from shared.config import MODELS
from . import lease
from .protocol import HISTORY, PACK
from .vast import RentalPolicy, offers


_RUNS = Path("trained-models/waltzer/remote")


def _directory(name: str) -> Path:
    """Keep run names single-component and identical on disk and in R2."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name):
        raise argparse.ArgumentTypeError("Use 1–63 lowercase letters, digits or hyphens; start with a letter or digit")
    return _RUNS / name


def _market(parser) -> None:
    """Apply the same limits during discovery, creation and replacement."""
    parser.add_argument("--gpu", default="RTX 5090", help="One GPU name as shown by Vast (default: RTX 5090)")
    market = parser.add_mutually_exclusive_group(required=True)
    market.add_argument("--bid", type=float, help="Interruptible GPU bid, USD/hour excluding disk")
    market.add_argument("--on-demand", action="store_true", help="Rent at the advertised on-demand rate instead of bidding")
    parser.add_argument("--max-hourly", type=float, required=True, help="Maximum GPU plus disk, USD/hour")
    parser.add_argument("--disk-gb", type=int, default=180)
    parser.add_argument("--max-download", type=float, default=0.002, help="Maximum inbound USD/GB (default 0.002)")
    parser.add_argument("--max-upload", type=float, default=0.01, help="Maximum outbound USD/GB (default 0.01)")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("configure", help="Store bucket-scoped S3 credentials locally (hidden prompts)")
    _market(commands.add_parser("offers", help="List eligible verified UK/EU offers without renting"))
    for command, help_text in (
        ("watch", "Follow the local dashboard read-only; Q detaches"),
        ("stop", "Ask the local controller to save and release its lease"),
        ("cleanup", "Reconcile a dead controller's saved lease, never an arbitrary instance ID"),
        ("fetch", "Restore the latest committed R2 history and checkpoints without renting"),
    ):
        action = commands.add_parser(command, help=help_text)
        action.add_argument("directory", metavar="NAME", type=_directory)
        if command == "fetch":
            action.add_argument("--history-only", action="store_true")
        elif command == "cleanup":
            action.add_argument("--yes", action="store_true", required=True, help="Authorize cleanup")
    action = commands.add_parser("run", help="Lease a GPU and train, with optional bounded replacements")
    action.add_argument("directory", metavar="NAME", type=_directory)
    action.add_argument("--yes", action="store_true", required=True, help="Authorize this rental")
    _market(action)
    action.add_argument("--model", choices=MODELS, required=True)
    action.add_argument("--resume", action="store_true", help="Require an existing, matching R2 run")
    action.add_argument("--minutes", type=int, required=True, help="Total lease lifetime including setup and replacements")
    action.add_argument("--budget", type=float, required=True, help="USD to reserve for compute, disk and transfers")
    action.add_argument("--replacements", type=int, default=0, help="Additional interrupted rentals allowed (default 0)")
    action.add_argument("--until-step", type=int, help="Explicit research stop at update 1 or a multiple of 100")
    action.add_argument("--pack-id", default=PACK.rsplit("/", 1)[1], help="Ordered manifest digest of a 32K/1024 pack")
    return parser


def _fetch(directory: Path, history_only: bool) -> None:
    """Copy verified files without ever deserializing remote weights on the controller."""
    from shared._checkpoint_io import lock_run
    from .storage import Bucket, RunStore
    from .transfer import download

    directory.mkdir(parents=True, exist_ok=True)
    with lock_run(directory):
        store = RunStore(Bucket(), directory.name)
        if not store.state["step"]:
            raise ValueError("No complete checkpoint published for this run")
        store.restore_history(directory)
        print(f"Update {store.state['step']}: {directory / HISTORY}")
        if not history_only:
            for name, item in store.state["files"].items():
                if name != HISTORY:
                    path = directory / "checkpoints" / item["sha256"] / name
                    download(path, store.bucket.get(item))
                    print(path)


def _execute(args) -> None:
    if args.command == "configure":
        from .credentials import configure

        configure()
        return
    if args.command in ("offers", "run"):
        policy = RentalPolicy(args.gpu, args.bid, args.disk_gb, args.max_download, args.max_upload, args.max_hourly)
        if args.command == "offers":
            print("Offer      Country  GPU                GPU+disk/h  Download/GB  Upload/GB")
            for offer in offers(policy):
                print(f"{offer.id:<10} {offer.country:<8} {offer.gpu:<18} ${offer.hourly:<10.4f} "
                      f"${offer.download:<11.5f} ${offer.upload:.5f}")
            return
        if not (args.minutes >= 5 and args.replacements >= 0 and math.isfinite(args.budget) and args.budget > 0):
            raise ValueError("Specify at least 5 minutes, a positive budget and a nonnegative replacement count")
        if args.until_step is not None and (args.until_step < 1 or (args.until_step != 1 and args.until_step % 100)):
            raise ValueError("--until-step must be 1 or a positive multiple of 100")
        from .controller import run

        run(args.directory, policy, model=args.model, prefix=f"packs/32k-ctx1024/{args.pack_id}",
            minutes=args.minutes, budget=args.budget, replacements=args.replacements,
            resume=args.resume, until=args.until_step)
        return

    directory = args.directory
    if args.command == "watch":
        from model_training.app import TrainingApp

        history = directory / HISTORY
        if not history.is_file():
            raise ValueError("No local history yet. Wait for preflight or use fetch --history-only.")
        TrainingApp(None, title=f"Waltzer · {directory.name} · read only", preview_mode="none",
                    log_path=directory / "training.log", history_path=history).run()
    elif args.command == "stop":
        label = lease.owner(directory)
        (directory / lease.STOP).write_text(label)
        print(f"Stop requested for {label}. Wait for the controller to confirm removal.")
    elif args.command == "cleanup":
        from shared._checkpoint_io import lock_run

        with lock_run(directory):
            label = lease.owner(directory)
            lease.cleanup(directory, label)
            print(f"No remaining instances for {label}.")
    elif args.command == "fetch":
        _fetch(directory, args.history_only)


def main() -> None:
    """Only `run --yes` can create a contract."""
    from botocore.exceptions import BotoCoreError, ClientError

    parser = _parser()
    try:
        _execute(parser.parse_args())
    except (BotoCoreError, ClientError) as error:
        code = error.response["Error"]["Code"] if isinstance(error, ClientError) else type(error).__name__
        parser.error(f"R2 request failed: {code}. Check the credentials, pack and run ownership.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
