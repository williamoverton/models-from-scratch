from datetime import date, timedelta

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(100, 999), 3)
        offsets = [rng.randint(-90, -1), 0, rng.randint(1, 90)]
        rng.shuffle(offsets)
        yield {
            "today": today.isoformat(),
            "records": "; ".join(
                f"R-{record}={(today + timedelta(days=offset)).isoformat()}"
                for record, offset in zip(ids, offsets)
            ),
        }


def prepare(*, task_id, case):
    today = date.fromisoformat(case["today"])
    entries = [entry.strip().split("=") for entry in case["records"].split(";")]
    record = next(
        record
        for record, retention_date in entries
        if date.fromisoformat(retention_date) < today
    )
    return Decision(fields=case, arguments={"record": record})


def resolve(record):
    return f"Record {record} flagged for disposal review"


RECORD_HOLDS = {
    "R-118": "on a legal hold",
    "R-233": "not on hold",
    "R-401": "on an audit hold",
    "R-517": "not on hold",
    "R-622": "on an administrative hold",
    "R-742": "not on hold",
}


def record_hold_cases(rng, count):
    for _ in range(count):
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        overdue, due_today, later = rng.sample(tuple(RECORD_HOLDS), 3)
        entries = [
            (overdue, today - timedelta(days=rng.randint(1, 90))),
            (due_today, today),
            (later, today + timedelta(days=rng.randint(1, 90))),
        ]
        rng.shuffle(entries)
        yield {
            "today": today.isoformat(),
            "records": "; ".join(f"{record}={due}" for record, due in entries),
        }


def prepare_record_hold(*, task_id, case):
    entries = (entry.split("=") for entry in case["records"].split("; "))
    overdue = next(
        record
        for record, due in entries
        if date.fromisoformat(due) < date.fromisoformat(case["today"])
    )
    return Decision(fields=case, arguments={"record_id": overdue})


def resolve_record_hold(record_id):
    return RECORD_HOLDS[record_id]


RETENTION_PERIODS = {
    "purchase orders": "7 years",
    "visitor logs": "1 year",
    "meeting minutes": "10 years",
    "routine drafts": "90 days",
}


def retention_policy_cases(rng, count):
    for _ in range(count):
        yield {"record_class": rng.choice(tuple(RETENTION_PERIODS))}


def prepare_archive_lookup(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve_retention_policy(record_class):
    return RETENTION_PERIODS[record_class]


BOX_SLOTS = {"BX-14": 12, "BX-28": 20, "BX-42": 30, "BX-71": 36}


def box_capacity_cases(rng, count):
    for _ in range(count):
        box_id = rng.choice(tuple(BOX_SLOTS))
        yield {
            "box_id": box_id,
            "occupied_slots": str(rng.randint(0, BOX_SLOTS[box_id])),
        }


def resolve_box_capacity(box_id, occupied_slots):
    return str(BOX_SLOTS[box_id] - int(occupied_slots))


REVIEW_REGISTER = (
    ("2026-07-02", "R-118", "deferred under hold"),
    ("2026-07-05", "R-233", "approved for disposal"),
    ("2026-07-05", "R-401", "retention extended"),
    ("2026-07-12", "R-517", "transferred to permanent storage"),
    ("2026-07-14", "R-622", "deferred under hold"),
    ("2026-07-19", "R-742", "approved for disposal"),
)


def review_outcomes_cases(rng, count):
    start = date(2026, 7, 1)
    for _ in range(count):
        first, last = sorted(rng.choices(range(20), k=2))
        yield {
            "from_date": (start + timedelta(days=first)).isoformat(),
            "to_date": (start + timedelta(days=last)).isoformat(),
        }


def resolve_review_outcomes(from_date, to_date):
    return (
        "; ".join(
            f"{record}: {decision}"
            for day, record, decision in REVIEW_REGISTER
            if from_date <= day <= to_date
        )
        or "none"
    )


SCHEMA = Schema(
    id="archive_retention_disposal",
    tools=(
        Tool(
            id="archive_retention_disposal",
            names=(
                "flag_record_for_disposal_review",
                "mark_retention_review",
                "request_record_disposal_review",
                "flag_archive_record_review",
                "mark_record_for_disposal_review",
                "submit_retention_review_flag",
                "flag_retained_record",
                "request_archive_disposal_review",
                "mark_archive_record_for_review",
                "flag_record_retention_review",
            ),
            descriptions=(
                "Flag the supplied record ID for disposal review, without disposing it.",
                "Mark a record for retention disposal review.",
                "Flag the identified archive record for review, not disposal.",
                "Request disposal review for the supplied record ID without deleting it.",
                "Mark one record for review of its retention disposal status.",
                "Submit a disposal-review flag for the identified record.",
                "Flag a record for a later disposal decision without disposing it.",
                "Identify a record for archive disposal review only.",
                "Record a review flag against the specified record ID.",
                "Mark the selected record for disposal review rather than disposal.",
            ),
            parameters=(Parameter(names=("record", "record_id")),),
        ),
        Tool(
            id="lookup_archive_retention_policy",
            names=("lookup_archive_retention_policy",),
            descriptions=("Return the default retention period for a record class.",),
            parameters=(Parameter(("record_class",)),),
        ),
        Tool(
            id="read_record_hold_status",
            names=("read_record_hold_status",),
            descriptions=("Report whether a sample archive record is on hold.",),
            parameters=(Parameter(("record_id",)),),
        ),
        Tool(
            id="estimate_archive_box_capacity",
            names=("estimate_archive_box_capacity",),
            descriptions=("Estimate remaining shelf space in an archive box.",),
            parameters=(
                Parameter(("box_id",)),
                Parameter(("occupied_slots",)),
            ),
        ),
        Tool(
            id="list_disposal_review_outcomes",
            names=("list_disposal_review_outcomes",),
            descriptions=(
                "List decisions from completed disposal reviews for a period.",
            ),
            parameters=(
                Parameter(("from_date",)),
                Parameter(("to_date",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="review",
            traces=(
                (
                    User(
                        (
                            "Today is {today}. Flag for disposal review the one record whose retention date is strictly before today; equality is not past. Entries are ID=retention date: {records}.",
                            "From {records} (record ID=retention date), flag for disposal review the record past its retention date as of {today}. A date equal to today is not past.",
                            "Review the ID=retention date entries {records} against {today}. Flag the record dated strictly earlier for disposal review; a date on today does not qualify.",
                            "Which archive record needs a disposal-review flag? On {today}, inspect {records} (ID=retention date) and select only a date before today, not equal to it.",
                            "The archive lists {records}, each as ID=retention date. As of {today}, flag for disposal review the one whose date has passed strictly before today; equality is not past.",
                            "Please flag the qualifying record for disposal review, not disposal. Today is {today}; {records} maps IDs to retention dates, and only dates earlier than today qualify.",
                            "Using {today} as the current date, find the record in {records} (ID=retention date) with a strictly earlier retention date and flag it for disposal review. Today itself is excluded.",
                            "One retention date in {records} precedes {today}. Treat entries as ID=retention date and flag that record for disposal review; a date equal to today is not past.",
                            "Flag for disposal review, without disposing, the record whose retention date is before {today}. The ID=retention date list is {records}; equality with today does not count.",
                            "From the archive entries {records} (ID=retention date), select the date strictly less than {today} and flag its record for disposal review rather than disposal.",
                            "As of {today}, which record in {records} has passed its retention date? Entries are ID=retention date; equality is not past. Flag the selected record for disposal review.",
                            "Check {records}, where each ID is paired with a retention date, against today ({today}). Only an earlier date qualifies; flag its record for disposal review.",
                        )
                    ),
                    Call("archive_retention_disposal"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="record_hold",
            traces=(
                (
                    User(
                        (
                            "Today is {today}. From these record IDs and retention dates, {records}, tell me whether the only strictly overdue record is on hold. Do not flag it.",
                            "Find the archive record whose retention date is before {today}, not equal to it: {records}. Check its hold status and leave the record unchanged.",
                        )
                    ),
                    Call("read_record_hold_status"),
                    Assistant(("The overdue record is {result}.",)),
                ),
            ),
            cases=record_hold_cases,
        ),
        Task(
            id="retention_policy",
            traces=(
                (
                    User(
                        (
                            "What default retention period does the sample archive policy set for {record_class} records?",
                            "For the fictional record class {record_class}, how long does the archive normally retain files before review?",
                        )
                    ),
                    Call("lookup_archive_retention_policy"),
                    Assistant(("Default retention: {result}.",)),
                ),
            ),
            cases=retention_policy_cases,
        ),
        Task(
            id="box_capacity",
            traces=(
                (
                    User(
                        (
                            "In the sample archive, {occupied_slots} slots in box {box_id} are occupied. How many slots are free?",
                            "Subtract the {occupied_slots} filled slots from the documented capacity of sample archive box {box_id}.",
                        )
                    ),
                    Call("estimate_archive_box_capacity"),
                    Assistant(("{result} slots remain free.",)),
                ),
            ),
            cases=box_capacity_cases,
        ),
        Task(
            id="review_outcomes",
            traces=(
                (
                    User(
                        (
                            "List the decisions from completed sample disposal reviews dated {from_date} through {to_date}, inclusive. Do not flag or dispose of anything.",
                            "Read the fictional disposal review register for {from_date} to {to_date}. Which completed decisions fall inside that date range?",
                        )
                    ),
                    Call("list_disposal_review_outcomes"),
                    Assistant(("Completed review decisions: {result}.",)),
                ),
            ),
            cases=review_outcomes_cases,
        ),
    ),
)


SIMULATIONS = {
    "archive_retention_disposal": (prepare, resolve),
    "read_record_hold_status": (prepare_record_hold, resolve_record_hold),
    "lookup_archive_retention_policy": (
        prepare_archive_lookup,
        resolve_retention_policy,
    ),
    "estimate_archive_box_capacity": (prepare_archive_lookup, resolve_box_capacity),
    "list_disposal_review_outcomes": (prepare_archive_lookup, resolve_review_outcomes),
}
