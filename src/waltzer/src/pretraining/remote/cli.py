"""Train on one Vast.ai machine or a distributed Waltzer fleet."""

import argparse
import math
import re
import subprocess
from pathlib import Path

from ..config import PACK_CONTEXT
from . import lease
from .protocol import DEFAULT_BATCH, DEFAULT_CONTEXT, HISTORY, PACK, PACK_ROOT
from .vast import RentalPolicy, offers

_RUNS = Path("trained-models/waltzer/remote")


def _directory(name: str) -> Path:
    """Keep run names single-component and identical on disk and in R2."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name):
        raise argparse.ArgumentTypeError("Use 1–63 lowercase letters, digits or hyphens; start with a letter or digit")
    return _RUNS / name


def _market(parser, *, fleet: bool = False) -> None:
    """Apply the same limits during discovery, creation and replacement."""
    parser.add_argument("--gpu", default="any" if fleet else "RTX 5090",
                        help="Exact Vast GPU name (default: any)" if fleet else "Vast GPU name (default: RTX 5090)")
    if fleet:
        parser.add_argument("--min-gpus", type=int, default=1, help="Minimum rented GPUs per machine (default 1)")
        parser.add_argument("--max-gpus", type=int, default=8, help="Maximum rented GPUs per machine (default 8)")
    else:
        parser.add_argument("--gpus", type=int, default=1, metavar="N",
                            help="Exact GPU count on one machine (default 1; multiple GPUs require native BF16)")
    market = parser.add_mutually_exclusive_group(required=True)
    market.add_argument("--bid", type=float, help=("Maximum interruptible bid per machine, USD/hour excluding disk"
                                                  if fleet else "Fixed interruptible bid per machine, USD/hour excluding disk"))
    market.add_argument("--on-demand", action="store_true", help="Rent at the advertised on-demand rate instead of bidding")
    parser.add_argument("--max-hourly", type=float, required=True, help="Maximum per machine including disk, USD/hour")
    parser.add_argument("--disk-gb", type=int, default=180)
    parser.add_argument("--max-download", type=float, default=0.002, help="Maximum inbound USD/GB (default 0.002)")
    parser.add_argument("--max-upload", type=float, default=0.01, help="Maximum outbound USD/GB (default 0.01)")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("configure", help="Store bucket-scoped S3 credentials locally (hidden prompts)")
    _market(commands.add_parser("offers", help="List eligible verified UK/EU offers without renting"))
    _market(commands.add_parser("fleet-offers", help="Rank eligible UK/EU machines by TFLOPS/$ without renting"),
            fleet=True)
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
    for name, description in (("run", "Train synchronously on one machine"),
                              ("fleet", "Train one model across all rented GPUs")):
        action = commands.add_parser(name, help=description)
        action.add_argument("directory", metavar="NAME", type=_directory)
        action.add_argument("--yes", action="store_true", required=True, help="Authorize this rental plan")
        _market(action, fleet=name == "fleet")
        action.add_argument("--resume", action="store_true", help="Require an existing, matching R2 run")
        action.add_argument("--minutes", type=int, required=True, help="Lease lifetime including setup and replacements")
        action.add_argument("--budget", type=float, required=True, help="Total USD for compute, disk and transfers")
        action.add_argument("--replacements", type=int, default=0, help="Additional interrupted rentals allowed (default 0)")
        action.add_argument("--until-step", type=int, help=("Stop at a multiple of --sync-steps per GPU" if name == "fleet"
                                                          else "Explicit research stop at update 1 or a multiple of 100"))
        action.add_argument("--pack-id", default=PACK.rsplit("/", 1)[1],
                            help=f"Ordered manifest digest of a 32K/{PACK_CONTEXT} pack")
        action.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT,
                            help=f"Positions per model window, 1–{PACK_CONTEXT} (default {DEFAULT_CONTEXT}; "
                                 "discard incomplete tails; keep fixed on resume)")
        if name == "fleet":
            action.add_argument("--batch-per-gpu", type=int, default=DEFAULT_BATCH, metavar="WINDOWS",
                                help="Windows per GPU per local update (default %(default)s; keep fixed on resume)")
            action.add_argument("--hosts", type=int, default=2, help="Distinct machines to rent (default 2)")
            action.add_argument("--offer", type=int, action="append", default=[], help="Pin one offer ID per host; repeat")
            action.add_argument("--sync-steps", type=int, default=500, help="Local AdamW updates per merge (default 500)")
        else:
            action.add_argument("--global-batch", type=int, metavar="WINDOWS",
                                help="Total windows per update, divisible by --gpus (default one per GPU; "
                                     "keep the total fixed on resume)")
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
    if args.command in ("offers", "run", "fleet-offers", "fleet"):
        fleet = args.command in ("fleet", "fleet-offers")
        policy = RentalPolicy(args.gpu, args.bid, args.disk_gb, args.max_download, args.max_upload, args.max_hourly,
                              min_gpus=args.min_gpus if fleet else args.gpus,
                              max_gpus=args.max_gpus if fleet else args.gpus, fleet=fleet)
        if args.command == "fleet-offers":
            print("Offer      Machine   Region GPUs  GPU                TFLOPS/$  GPU+disk/h  Download/GB  Upload/GB")
            for o in offers(policy):
                print(f"{o.id:<10} {o.machine_id:<9} {o.country:<6} {o.gpus:<5} {o.gpu:<18} {o.tflops/o.hourly:<9.1f} "
                      f"${o.hourly:<10.4f} ${o.download:<11.5f} ${o.upload:.5f}")
            return
        if args.command == "offers":
            print("Offer      Country  GPUs  GPU                Host+disk/h Download/GB  Upload/GB")
            for offer in offers(policy):
                print(f"{offer.id:<10} {offer.country:<8} {offer.gpus:<5} {offer.gpu:<18} ${offer.hourly:<10.4f} "
                      f"${offer.download:<11.5f} ${offer.upload:.5f}")
            return
        if not (args.minutes >= 5 and args.replacements >= 0 and math.isfinite(args.budget) and args.budget > 0):
            raise ValueError("Specify at least 5 minutes, a positive budget and a nonnegative replacement count")
        options = {
            "prefix": f"{PACK_ROOT}/{args.pack_id}", "context_length": args.context_length,
            "minutes": args.minutes, "budget": args.budget, "replacements": args.replacements,
            "resume": args.resume, "until": args.until_step,
        }
        if fleet:
            from .fleet import run

            run(args.directory, policy, hosts=args.hosts, ids=args.offer, interval=args.sync_steps,
                batch_per_gpu=args.batch_per_gpu, **options)
        else:
            from .controller import run

            if args.until_step is not None and (args.until_step < 1 or (args.until_step != 1 and args.until_step % 100)):
                raise ValueError("--until-step must be 1 or a positive multiple of 100")
            run(args.directory, policy, global_batch=args.global_batch, **options)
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
    """Only `run --yes` and `fleet --yes` can create contracts."""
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
