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
        ids = rng.sample(range(100, 999), 3)
        counts = rng.sample(range(5, 300), 3)
        yield {
            "changes": "; ".join(
                f"C-{change}={lines}" for change, lines in zip(ids, counts)
            )
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["changes"].split(";")]
    change = max(entries, key=lambda entry: int(entry[1]))[0]
    return Decision(fields=case, arguments={"change": change})


def resolve(change):
    return f"Inspected change: {change}"


def file_rank_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 999), 3)
        files = rng.sample(range(1, 25), 3)
        distinct_lines = sorted(rng.sample(range(25, 300), 3), reverse=True)
        lines_by_file_count = dict(zip(sorted(files), distinct_lines))
        yield {
            "changes": "; ".join(
                f"C-{change}={files_touched},{lines_by_file_count[files_touched]}"
                for change, files_touched in zip(ids, files)
            )
        }


def resolve_file_rank(changes):
    entries = [entry.split("=") for entry in changes.split("; ")]
    entries.sort(key=lambda entry: int(entry[1].split(",")[0]), reverse=True)
    return ", ".join(change for change, _ in entries)


def insertions_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 999), 3)
        insertions = rng.sample(range(0, 201), 3)
        deletions = rng.choices(range(0, 201), k=3)
        yield {
            "insertion_counts": "; ".join(
                f"C-{change}={added},{removed}"
                for change, added, removed in zip(ids, insertions, deletions)
            )
        }


def resolve_insertions(insertion_counts):
    entries = [entry.split("=") for entry in insertion_counts.split("; ")]
    change, _ = max(entries, key=lambda entry: int(entry[1].split(",")[0]))
    return change


_CHANGE_RECORDS = {
    "C-104": (("docs/guide.md", 18), ("docs/index.md", 3)),
    "C-126": (("src/cart.py", 26), ("examples/cart_demo.py", 8)),
    "C-148": (("src/search.py", 32), ("tests/test_search.py", 24)),
    "C-207": (("docs/changelog.md", 9),),
    "C-256": (("src/plots.py", 45), ("examples/scatter.py", 12), ("docs/charts.md", 6)),
}


def file_totals_cases(rng, count):
    for _ in range(count):
        yield {"change": rng.choice(tuple(_CHANGE_RECORDS))}


def resolve_file_totals(change):
    return "; ".join(f"{path}: {lines}" for path, lines in _CHANGE_RECORDS[change])


_CHANGE_LABELS = {
    "C-104": ("docs", "ready"),
    "C-126": ("needs review",),
    "C-148": ("ready", "tests passed"),
    "C-207": (),
    "C-256": ("design review", "docs"),
}


def resolve_labels(change):
    return ", ".join(_CHANGE_LABELS[change]) or "none"


SCHEMA = Schema(
    id="source_inspect_largest_change",
    tools=(
        Tool(
            id="source_inspect_largest_change",
            names=(
                "inspect_change",
                "view_change",
                "report_inspected_change",
                "acknowledge_change_inspection",
                "return_inspected_change",
                "show_inspected_change",
                "report_change_inspection",
                "confirm_change_inspection",
                "echo_inspected_change",
                "identify_inspected_change",
            ),
            descriptions=(
                "Inspect the supplied change.",
                "View a change by ID.",
                "Report the supplied change ID as inspected.",
                "Acknowledge inspection of the given change identifier.",
                "Return an inspection message for the supplied change.",
                "Show the ID of the inspected change.",
                "Report inspection of a change by ID.",
                "Confirm the supplied change ID in an inspection message.",
                "Echo the change identifier as inspected.",
                "Identify the supplied change as inspected.",
            ),
            parameters=(Parameter(names=("change", "change_id")),),
        ),
        Tool(
            id="show_change_file_totals",
            names=("show_change_file_totals",),
            descriptions=(
                "List per-file line totals for a change without opening the change itself.",
            ),
            parameters=(Parameter(("change",)),),
        ),
        Tool(
            id="compare_changed_file_counts",
            names=("compare_changed_file_counts",),
            descriptions=("Rank changes by the number of changed files.",),
            parameters=(Parameter(("changes",)),),
        ),
        Tool(
            id="find_change_insertions",
            names=("find_change_insertions",),
            descriptions=(
                "Find the change with the most inserted lines, excluding deletions.",
            ),
            parameters=(Parameter(("insertion_counts",)),),
        ),
        Tool(
            id="summarize_change_labels",
            names=("summarize_change_labels",),
            descriptions=("List the review labels attached to a specified change.",),
            parameters=(Parameter(("change",)),),
        ),
    ),
    tasks=(
        Task(
            id="inspect",
            traces=(
                (
                    User(
                        (
                            "Inspect the change with the most changed lines. Change ID=total changed lines: {changes}.",
                            "For {changes} (change ID=changed lines), inspect the change with the largest count.",
                            "In {changes}, each entry is change ID=changed lines. Inspect the largest change.",
                            "Compare changed-line counts in {changes} (ID=count) and inspect the highest.",
                            "Inspect the ID with the maximum changed lines in {changes}; entries are ID=count.",
                            "From {changes}, where each ID equals its changed-line count, inspect the greatest count.",
                            "Which change has the most changed lines in {changes}? Entries are ID=count; inspect it.",
                            "Using {changes} as change ID=total changed lines, inspect the largest by count.",
                            "Find the maximum line count in {changes} (ID=changed lines) and inspect that change.",
                            "Inspect the change associated with the highest count in {changes}; format is ID=changed lines.",
                            "Among {changes}, select and inspect the change with the most lines changed; ID=count.",
                            "Entries {changes} give change IDs and changed-line counts as ID=count. Inspect the highest.",
                        )
                    ),
                    Call("source_inspect_largest_change"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="file_rank",
            traces=(
                (
                    User(
                        (
                            "These entries are change ID=files touched,changed lines: {changes}. Rank the IDs from most to fewest files touched, ignoring line counts.",
                            "Order the changes by file count, highest first. In {changes}, the number before each comma is files touched and the one after is changed lines.",
                        )
                    ),
                    Call("compare_changed_file_counts"),
                    Assistant(
                        (
                            "File-count ranking: {result}.",
                            "Most files touched to fewest: {result}.",
                        )
                    ),
                ),
            ),
            cases=file_rank_cases,
        ),
        Task(
            id="insertions",
            traces=(
                (
                    User(
                        (
                            "Which change added the most lines, ignoring deleted lines? The entries are change ID=insertions,deletions: {insertion_counts}.",
                            "From {insertion_counts} (ID=added,removed lines), give the ID with the highest added-line count.",
                        )
                    ),
                    Call("find_change_insertions"),
                    Assistant(
                        (
                            "Most insertions: {result}.",
                            "The change with the most added lines is {result}.",
                        )
                    ),
                ),
            ),
            cases=insertions_cases,
        ),
        Task(
            id="file_totals",
            traces=(
                (
                    User(
                        (
                            "For sample change {change}, give the changed-line total for each file without opening the diff.",
                            "Show how many lines changed per file in the summary for {change}. Do not show the changed lines themselves.",
                        )
                    ),
                    Call("show_change_file_totals"),
                    Assistant(
                        (
                            "Per-file changed lines: {result}.",
                            "Changed-line totals by path: {result}.",
                        )
                    ),
                ),
            ),
            cases=file_totals_cases,
        ),
        Task(
            id="labels",
            traces=(
                (
                    User(
                        (
                            "What review labels are attached to sample change {change}?",
                            "List the review tags already on {change}, without opening the change or editing any tags.",
                        )
                    ),
                    Call("summarize_change_labels"),
                    Assistant(
                        (
                            "Review labels: {result}.",
                            "The change has the following review labels: {result}.",
                        )
                    ),
                ),
            ),
            cases=file_totals_cases,
        ),
    ),
)


SIMULATIONS = {
    "source_inspect_largest_change": (prepare, resolve),
    "compare_changed_file_counts": (direct_case, resolve_file_rank),
    "find_change_insertions": (direct_case, resolve_insertions),
    "show_change_file_totals": (direct_case, resolve_file_totals),
    "summarize_change_labels": (direct_case, resolve_labels),
}
