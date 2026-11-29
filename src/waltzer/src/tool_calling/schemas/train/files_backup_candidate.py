from datetime import date, timedelta
from decimal import Decimal


from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        ids = rng.sample([f"FILE-{n}" for n in range(100, 200)], 3)
        target_type = rng.choice(("csv", "pdf", "txt"))
        other_type = rng.choice(
            [kind for kind in ("csv", "pdf", "txt") if kind != target_type]
        )
        cutoff = rng.randint(10, 50)
        records = [
            (ids[0], target_type, cutoff + rng.randint(1, 20)),
            (ids[1], target_type, rng.randint(1, cutoff)),
            (ids[2], other_type, cutoff + rng.randint(1, 20)),
        ]
        rng.shuffle(records)
        yield {
            "files": "; ".join(
                f"{identifier} type={kind} age={age} days"
                for identifier, kind, age in records
            ),
            "type": target_type,
            "cutoff": str(cutoff),
        }


def prepare(*, task_id, case):
    candidates = []
    for entry in case["files"].split("; "):
        identifier, kind, age, _ = entry.split()
        if kind[5:] == case["type"] and int(age[4:]) > int(case["cutoff"]):
            candidates.append(identifier)
    (identifier,) = candidates
    return Decision(fields=case, arguments={"file": identifier})


def resolve(file):
    return f"Marked for backup: {file}"


_BACKUP_POLICIES = {
    "active": "Hourly snapshots; keep 48 hours",
    "standard": "Nightly snapshots; keep 14 days",
    "archive": "Weekly snapshots; keep 12 weeks",
}

# The same fixed demo backup log is used for every generated listing.
_BACKUP_DATES = {
    f"FILE-{number}": f"{date(2026, 11, 1) + timedelta(days=offset % 28)}T{offset % 24:02d}:00:00Z"
    for offset, number in enumerate(range(100, 200))
}


def _prepare_last_backup(*, task_id, case):
    file_id = prepare(task_id=task_id, case=case).arguments["file"]
    return Decision(fields=case, arguments={"file_id": file_id})


def _policy_cases(rng, count):
    for _ in range(count):
        yield {"storage_tier": rng.choice(tuple(_BACKUP_POLICIES))}


def _snapshot_cases(rng, count):
    for _ in range(count):
        sizes = [str(rng.randrange(8, 400, 4)) for _ in range(rng.randint(2, 5))]
        yield {
            "file_sizes": ", ".join(sizes),
            "compression_ratio": rng.choice(("0.25", "0.50", "0.75", "1.00")),
        }


def _exclusion_cases(rng, count):
    for _ in range(count):
        yield {
            "file_id": rng.choice(tuple(_BACKUP_DATES)),
            "reason": rng.choice(
                ("rebuildable cache", "temporary export", "test artifact")
            ),
        }


def _read_last_backup_time(file_id):
    return _BACKUP_DATES[file_id]


def _preview_backup_policy(storage_tier):
    return _BACKUP_POLICIES[storage_tier]


def _estimate_snapshot_space(file_sizes, compression_ratio):
    total = sum(map(int, file_sizes.split(", ")))
    return f"{Decimal(total) * Decimal(compression_ratio):.2f} MB"


def _mark_backup_exclusion(file_id, reason):
    return f"Excluded from simulated backups: {file_id} ({reason})"


SCHEMA = Schema(
    id="files_backup_candidate",
    tools=(
        Tool(
            id="files_backup_candidate",
            names=(
                "mark_file_for_backup",
                "select_backup_file",
                "flag_file_for_backup",
                "record_backup_candidate",
                "mark_backup_candidate",
                "report_file_for_backup",
                "identify_backup_file",
                "register_file_for_backup",
                "select_file_for_backup",
                "record_file_backup_selection",
            ),
            descriptions=(
                "Mark a file for simulated backup.",
                "Select a file ID for backup.",
                "Record the supplied file ID as a simulated backup candidate.",
                "Flag the specified file for simulated backup.",
                "Report which file is selected for backup.",
                "Mark a named file ID for backup without performing a backup.",
                "Identify the file selected for simulated backup.",
                "Register the specified file as a backup candidate.",
                "Return the file ID marked for backup.",
                "Record a file selection for simulated backup.",
            ),
            parameters=(Parameter(names=("file", "file_id")),),
        ),
        Tool(
            id="preview_backup_policy",
            names=("preview_backup_policy",),
            descriptions=("Show the backup schedule for a storage tier.",),
            parameters=(Parameter(("storage_tier",)),),
        ),
        Tool(
            id="estimate_snapshot_space",
            names=("estimate_snapshot_space",),
            descriptions=("Estimate the space needed for a snapshot.",),
            parameters=(
                Parameter(("file_sizes",)),
                Parameter(("compression_ratio",)),
            ),
        ),
        Tool(
            id="mark_backup_exclusion",
            names=("mark_backup_exclusion",),
            descriptions=("Label a file as excluded from future backups.",),
            parameters=(
                Parameter(("file_id",)),
                Parameter(("reason",)),
            ),
        ),
        Tool(
            id="read_last_backup_time",
            names=("read_last_backup_time",),
            descriptions=("Look up when a file was last backed up.",),
            parameters=(Parameter(("file_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="backup",
            traces=(
                (
                    User(
                        (
                            "Files: {files}. Mark the {type} file older than {cutoff} days for backup; older means strictly more days.",
                            "Select for backup the file in {files} with type {type} and age strictly greater than {cutoff} days.",
                            "From {files}, mark the {type} file whose age exceeds {cutoff} days for backup.",
                            "Which {type} file in {files} is more than {cutoff} days old? Select it for backup.",
                            "Choose the backup candidate from {files} with type {type} and age over {cutoff} days, not equal to the cutoff.",
                            "Find and mark the file in {files} for backup if its type is {type} and its age is strictly above {cutoff} days.",
                            "Select the {type} file older than {cutoff} days from {files} for backup; an age equal to the cutoff does not qualify.",
                            "File records: {files}. Mark for backup the {type} file aged strictly more than {cutoff} days.",
                            "Using {files}, identify the file to back up with type {type} and an age exceeding {cutoff} days.",
                            "Mark the backup candidate in {files}: its type must be {type} and its age must be greater than {cutoff} days.",
                            "Among {files}, select for backup the {type} file with age above {cutoff} days, excluding equality.",
                            "Pick the {type} file from {files} for backup when its age is strictly greater than {cutoff} days.",
                        )
                    ),
                    Call("files_backup_candidate"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_last_backup_time",
            traces=(
                (
                    User(
                        (
                            "From {files}, find the {type} file older than {cutoff} days and show its last backup timestamp. Do not mark it for backup.",
                            "Show the sample log’s latest backup timestamp for the {type} entry strictly more than {cutoff} days old: {files}. Read only.",
                        )
                    ),
                    Call("read_last_backup_time"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="preview_backup_policy",
            traces=(
                (
                    User(
                        (
                            "When are snapshots scheduled for the sample {storage_tier} tier, and how long are they retained?",
                            "Show the demo snapshot cadence and retention period for {storage_tier} storage without changing anything.",
                        )
                    ),
                    Call("preview_backup_policy"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_policy_cases,
        ),
        Task(
            id="estimate_snapshot_space",
            traces=(
                (
                    User(
                        (
                            "Files are {file_sizes} MB. Compressed size is {compression_ratio} times original size. Estimate the stored snapshot size in MB.",
                            "Use the retained fraction {compression_ratio} on the combined file sizes {file_sizes} MB. How many MB would the snapshot occupy?",
                        )
                    ),
                    Call("estimate_snapshot_space"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_snapshot_cases,
        ),
        Task(
            id="mark_backup_exclusion",
            traces=(
                (
                    User(
                        (
                            "In the sample register, label {file_id} to skip future backups because it is a {reason}.",
                            "Add a simulated backup exclusion for {file_id}, with {reason} noted as the reason.",
                        )
                    ),
                    Call("mark_backup_exclusion"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_exclusion_cases,
        ),
    ),
)


SIMULATIONS = {
    "files_backup_candidate": (prepare, resolve),
    "read_last_backup_time": (_prepare_last_backup, _read_last_backup_time),
    "preview_backup_policy": (direct_case, _preview_backup_policy),
    "estimate_snapshot_space": (direct_case, _estimate_snapshot_space),
    "mark_backup_exclusion": (direct_case, _mark_backup_exclusion),
}
