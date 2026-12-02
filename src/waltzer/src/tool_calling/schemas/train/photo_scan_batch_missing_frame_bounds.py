"""Separate documented scan gaps from rejects and unresolved frame identities."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _fixtures():
    rng = Random(50381)
    records = {}
    for number in rng.sample(range(10000, 99000), 384):
        batch = f"B{number}"
        first = rng.randrange(1, 31)
        last = first + rng.randrange(4, 7)
        frames = list(range(first, last + 1))
        rng.shuffle(frames)
        files = [f"s{n}.tif" for n in rng.sample(range(100, 900), 4)]
        scanned = dict(zip(files[:2], frames[:2]))
        if rng.getrandbits(1):
            scanned[files[2]] = frames[0]
        if rng.getrandbits(1):
            scanned[files[3]] = None
        rejects = (
            {frames[2]: rng.choice(("crease", "density", "focus"))}
            if rng.randrange(3)
            else {}
        )
        receipt = {}
        for file, frame in scanned.items():
            action = rng.choice(("retain", "retain", "retain", "omit", "reassign"))
            if action != "omit":
                receipt[file] = frame if action == "retain" else rng.choice(frames)
        records[batch] = {
            "first": first,
            "last": last,
            "ends": rng.choice(("both closed", "start open", "end open", "both open")),
            "scans": scanned,
            "rejects": rejects,
            "candidates": sorted(frames[3:5]),
            "receipt": receipt,
        }
    return records


BATCHES = _fixtures()


def _cases(rng, count):
    for batch in rng.choices(tuple(BATCHES), k=count):
        yield {"batch": batch}


def _bounds(batch):
    row = BATCHES[batch]
    return {
        "observed": f"{row['first']}–{row['last']}",
        "ends": row["ends"],
        "ledger": f"{batch}/scan",
    }


def _inventory(batch):
    scans = BATCHES[batch]["scans"]
    assigned = [frame for frame in scans.values() if frame is not None]
    duplicates = {frame for frame in assigned if assigned.count(frame) > 1}
    return {
        "files": scans,
        "duplicates": _numbers(duplicates),
        "receipt": f"{batch}/ingest",
    }


def _rejects(batch):
    rejects = BATCHES[batch]["rejects"]
    return {
        "entries": rejects,
        "summary": ", ".join(f"{n}: {reason}" for n, reason in rejects.items())
        or "none",
    }


def _numbers(frames):
    return ", ".join(map(str, sorted(frames))) or "none"


def _reconcile(ledger):
    row = BATCHES[ledger.removesuffix("/scan")]
    scans = row["scans"]
    uncertain = set(row["candidates"]) if None in scans.values() else set()
    rejected = set(row["rejects"])
    physical = set(range(row["first"], row["last"] + 1))
    absent = physical - set(scans.values()) - uncertain - rejected
    return {
        "absent": _numbers(absent),
        "rejected": _numbers(rejected),
        "uncertain": _numbers(uncertain),
        "unlabeled": next(
            (file for file, frame in scans.items() if frame is None), "none"
        ),
    }


def _verify(receipt):
    row = BATCHES[receipt.removesuffix("/ingest")]
    scans, imported = row["scans"], row["receipt"]
    diffs = []
    for file in sorted(scans.keys() | imported.keys()):
        before = scans.get(file, "not listed")
        after = imported.get(file, "not imported")
        if before != after:
            diffs.append(f"{file}: catalog {before}, ingest {after}")
    return {
        "status": "different" if diffs else "match",
        "differences": "; ".join(diffs) or "none",
    }


BATCH = Parameter(("batch", "batch_id"))

SCHEMA = Schema(
    id="photo_scan_batch_missing_frame_bounds",
    tools=(
        Tool(
            "bounds",
            ("read_film_extent", "sleeve_frame_bounds"),
            (
                "Read observed frames and closed ends.",
                "Get the physical sleeve count and reconciliation ledger.",
            ),
            (BATCH,),
        ),
        Tool(
            "inventory",
            ("list_scan_files", "frame_file_index"),
            (
                "List scan files, assigned frames and duplicates.",
                "Read the scan catalog and related ingest receipt.",
            ),
            (BATCH,),
        ),
        Tool(
            "rejects",
            ("read_reject_log", "batch_scan_rejects"),
            (
                "List logged frame rejects and reasons.",
                "Read failed scans, not gaps inferred from file names.",
            ),
            (BATCH,),
        ),
        Tool(
            "reconcile",
            ("reconcile_scan_gaps", "review_absent_frames"),
            (
                "Compare sleeve, scan and rejection evidence by ledger.",
                "Classify confirmed absences and uncertain identifications.",
            ),
            (Parameter(("ledger", "scan_ledger")),),
        ),
        Tool(
            "verify",
            ("compare_ingest_receipt", "check_import_assignments"),
            (
                "Compare ingest receipts to catalog frame assignments.",
                "Check actual imported file mappings against the scan index.",
            ),
            (Parameter(("receipt", "ingest_receipt")),),
        ),
    ),
    tasks=(
        Task(
            "extent",
            (
                (
                    User(
                        (
                            "Which frame numbers were physically observed in {batch}, and are both ends accounted for?",
                            "Read the sleeve bounds for {batch}; I need to know which ends are open.",
                            "What's the documented physical frame run for {batch}, including endpoint certainty?",
                        )
                    ),
                    Call("bounds", batch="{batch}"),
                    Assistant(("Observed frames: {result.observed}; {result.ends}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "duplicates",
            (
                (
                    User(
                        (
                            "In the scan index for {batch}, which frame numbers have multiple files?",
                            "Check {batch} for duplicate frame assignments, not missing frame numbers.",
                            "Do any scan files in {batch} point to the same frame?",
                        )
                    ),
                    Call("inventory", batch="{batch}"),
                    Assistant(
                        (
                            "Frames with more than one indexed file: {result.duplicates}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reject_log",
            (
                (
                    User(
                        (
                            "Which frames were logged as rejected in {batch}, and why?",
                            "Read actual reject notes for {batch}; don't infer failures from gaps.",
                            "Before we talk about rescans, show me the recorded rejection reasons for {batch}.",
                        )
                    ),
                    Call("rejects", batch="{batch}"),
                    Assistant(("Logged rejects and reasons: {result.summary}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "gap_review",
            (
                (
                    User(
                        (
                            "Review {batch} for true scan gaps versus rejects or unlabeled scans. Don't queue anything.",
                            "For {batch}, separate documented missing scans, rejects and uncertain frame IDs. Leave the batch alone.",
                            "What is definitely unscanned in the observed sleeve run for {batch}, and what is only unresolved or rejected? Read only.",
                        )
                    ),
                    Call("bounds", save_as="sleeve", batch="{batch}"),
                    Call("reconcile", ledger="{sleeve.ledger}"),
                    Assistant(
                        (
                            "Within {sleeve.observed} ({sleeve.ends}), confirmed absent: {result.absent}; rejected: {result.rejected}. Unlabeled file: {result.unlabeled}; candidate frames: {result.uncertain}. Nothing queued.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "import_audit",
            (
                (
                    User(
                        (
                            "Did the ingest for {batch} preserve the scan catalog's file-to-frame assignments?",
                            "Compare the actual import receipt for {batch} against the scan index, not just the file count.",
                            "Audit which scan assignments changed when {batch} was imported.",
                        )
                    ),
                    Call("inventory", save_as="catalog", batch="{batch}"),
                    Call("verify", receipt="{catalog.receipt}"),
                    Assistant(
                        (
                            "Import comparison: {result.status}. File-level differences: {result.differences}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "bounds": (direct_case, _bounds),
    "inventory": (direct_case, _inventory),
    "rejects": (direct_case, _rejects),
    "reconcile": (direct_case, _reconcile),
    "verify": (direct_case, _verify),
}
