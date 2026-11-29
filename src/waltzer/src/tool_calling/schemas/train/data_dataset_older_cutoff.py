from datetime import date, timedelta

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
        cutoff = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(100, 999), 3)
        offsets = [rng.randint(-90, -1), 0, rng.randint(1, 90)]
        rng.shuffle(offsets)
        entries = list(zip(ids, offsets))
        rng.shuffle(entries)
        yield {
            "cutoff": cutoff.isoformat(),
            "datasets": "; ".join(
                f"DS-{identifier}={(cutoff + timedelta(days=offset)).isoformat()}"
                for identifier, offset in entries
            ),
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["datasets"].split(";")]
    dataset = next(
        identifier for identifier, created in entries if created < case["cutoff"]
    )
    return Decision(fields=case, arguments={"dataset": dataset})


def resolve(dataset):
    return f"Flagged dataset {dataset}"


DATASET_LOG = {
    "DS-142": (
        "approved",
        ("2025-11-30T09:00Z", "2025-12-18T09:15Z", "2026-01-12T08:00Z"),
    ),
    "DS-317": ("awaiting review", ("2025-12-05T16:30Z", "2026-01-20T16:50Z")),
    "DS-506": ("needs metadata", ("2025-12-20T11:30Z", "2026-01-08T10:00Z")),
    "DS-738": ("exempt", ("2026-01-04T07:20Z", "2026-01-24T07:45Z")),
}


def month_cases(rng, count):
    for _ in range(count):
        anchor = date(2025, 9, 1) + timedelta(days=rng.randrange(180))
        entries = []
        for identifier in rng.sample(range(100, 999), rng.randint(3, 7)):
            created = anchor + timedelta(days=rng.randrange(90))
            entries.append(f"DS-{identifier}={created.isoformat()}")
        yield {"datasets": "; ".join(entries)}


def resolve_months(datasets):
    counts = {}
    for entry in datasets.split("; "):
        month = date.fromisoformat(entry.split("=")[1]).strftime("%Y-%m")
        counts[month] = counts.get(month, 0) + 1
    return "; ".join(f"{month}: {counts[month]}" for month in sorted(counts))


def age_cases(rng, count):
    for _ in range(count):
        created = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
        reference = created + timedelta(days=rng.randint(0, 180))
        yield {
            "creation_date": created.isoformat(),
            "reference_date": reference.isoformat(),
        }


def resolve_age(creation_date, reference_date):
    age = date.fromisoformat(reference_date) - date.fromisoformat(creation_date)
    return f"{age.days} days"


def refresh_cases(rng, count):
    windows = (
        "2025-11-01 to 2025-12-10",
        "2025-12-01 to 2025-12-31",
        "2026-01-01 to 2026-01-31",
    )
    for _ in range(count):
        yield {
            "dataset_id": rng.choice(tuple(DATASET_LOG)),
            "date_range": rng.choice(windows),
        }


def resolve_refresh(dataset_id, date_range):
    start, end = date_range.split(" to ")
    return (
        ", ".join(ts for ts in DATASET_LOG[dataset_id][1] if start <= ts[:10] <= end)
        or "no refreshes"
    )


def review_label_cases(rng, count):
    for _ in range(count):
        yield {"dataset_id": rng.choice(tuple(DATASET_LOG))}


def resolve_review_label(dataset_id):
    return DATASET_LOG[dataset_id][0]


SCHEMA = Schema(
    id="data_dataset_older_cutoff_flag",
    tools=(
        Tool(
            id="data_dataset_older_cutoff_flag",
            names=(
                "flag_sample_dataset",
                "mark_dataset_for_review",
                "flag_dataset_for_review",
                "mark_dataset_review",
                "flag_dataset_id",
                "submit_dataset_flag",
                "record_dataset_review_flag",
                "request_dataset_review",
                "identify_dataset_for_review",
                "add_dataset_review_flag",
            ),
            descriptions=(
                "Flag the specified dataset for review.",
                "Record a dataset flag.",
                "Flag the given dataset ID for review.",
                "Mark the specified dataset for a review.",
                "Record a review flag for the supplied dataset.",
                "Submit the chosen dataset identifier as flagged.",
                "Register a flag against the named dataset.",
                "Request review of the specified dataset by ID.",
                "Identify the provided dataset for review.",
                "Add a review flag for the given dataset ID.",
            ),
            parameters=(Parameter(names=("dataset", "dataset_id")),),
        ),
        Tool(
            id="calculate_dataset_age_days",
            names=("calculate_dataset_age_days",),
            descriptions=(
                "Return the age in days of a dataset with a known creation date.",
            ),
            parameters=(
                Parameter(("creation_date",)),
                Parameter(("reference_date",)),
            ),
        ),
        Tool(
            id="list_dataset_refresh_events",
            names=("list_dataset_refresh_events",),
            descriptions=(
                "List refresh timestamps for a dataset, excluding initial creation.",
            ),
            parameters=(
                Parameter(("dataset_id",)),
                Parameter(("date_range",)),
            ),
        ),
        Tool(
            id="count_datasets_by_creation_month",
            names=("count_datasets_by_creation_month",),
            descriptions=(
                "Group creation records by calendar month and report counts.",
            ),
            parameters=(Parameter(("datasets",)),),
        ),
        Tool(
            id="read_dataset_review_label",
            names=("read_dataset_review_label",),
            descriptions=(
                "Return a dataset's current review label without changing it.",
            ),
            parameters=(Parameter(("dataset_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Flag the dataset created strictly before {cutoff}. Entries are ID=creation date: {datasets}.",
                            "From {datasets} (ID=creation date), flag the dataset older than {cutoff}; a date equal to the cutoff does not qualify.",
                            "Flag the dataset with a creation date earlier than {cutoff}, not equal to it; ID=date entries: {datasets}.",
                            "Given {datasets} as dataset ID=creation date, flag the one created strictly before {cutoff}.",
                            "Which dataset should be flagged? Its creation date must precede {cutoff}; {datasets} lists ID=date.",
                            "Review {datasets} (ID=creation date) and flag the dataset created before, but not on, {cutoff}.",
                            "Using creation dates in {datasets} (ID=date), flag the dataset older than the exclusive cutoff {cutoff}.",
                            "Find and flag the dataset created prior to {cutoff}; equality is excluded. Dataset ID=creation date: {datasets}.",
                            "Please flag the dataset whose creation date is strictly less than {cutoff}, from ID=date entries {datasets}.",
                            "From the dataset creation dates {datasets} (ID=date), flag the one before {cutoff}; the cutoff itself does not count.",
                            "Identify and flag the dataset predating {cutoff} in {datasets}, where entries are ID=creation date and equality is excluded.",
                            "The cutoff is {cutoff}; flag the dataset created earlier, not on that date, using {datasets} (ID=creation date).",
                        )
                    ),
                    Call("data_dataset_older_cutoff_flag"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="creation_months",
            traces=(
                (
                    User(
                        (
                            "Group these dataset creation records by calendar month and count each group: {datasets}. No flags.",
                            "Here are dataset IDs and their creation dates: {datasets}. Give the totals organized by year and month.",
                        )
                    ),
                    Call("count_datasets_by_creation_month"),
                    Assistant(("Monthly creation counts: {result}.",)),
                ),
            ),
            cases=month_cases,
        ),
        Task(
            id="dataset_age",
            traces=(
                (
                    User(
                        (
                            "How many days old was a dataset created on {creation_date} as of {reference_date}?",
                            "A dataset opened on {creation_date}. Give the number of elapsed days through the reference date {reference_date}.",
                        )
                    ),
                    Call("calculate_dataset_age_days"),
                    Assistant(("The dataset was {result} old.",)),
                ),
            ),
            cases=age_cases,
        ),
        Task(
            id="refresh_history",
            traces=(
                (
                    User(
                        (
                            "Show the recorded refreshes for {dataset_id} during {date_range}, including both dates. Exclude initial creation.",
                            "Which refresh timestamps does the sample log have for dataset {dataset_id} in the inclusive window {date_range}?",
                        )
                    ),
                    Call("list_dataset_refresh_events"),
                    Assistant(("Refresh history: {result}.",)),
                ),
            ),
            cases=refresh_cases,
        ),
        Task(
            id="review_label",
            traces=(
                (
                    User(
                        (
                            "What review label is already on {dataset_id} in the sample registry?",
                            "Read the current review label for dataset {dataset_id}. Do not change it.",
                        )
                    ),
                    Call("read_dataset_review_label"),
                    Assistant(("Current review label: {result}.",)),
                ),
            ),
            cases=review_label_cases,
        ),
    ),
)


SIMULATIONS = {
    "data_dataset_older_cutoff_flag": (prepare, resolve),
    "count_datasets_by_creation_month": (direct_case, resolve_months),
    "calculate_dataset_age_days": (direct_case, resolve_age),
    "list_dataset_refresh_events": (direct_case, resolve_refresh),
    "read_dataset_review_label": (direct_case, resolve_review_label),
}
