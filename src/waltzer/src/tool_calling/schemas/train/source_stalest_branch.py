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
        ages = rng.sample(range(1, 100), 3)
        yield {
            "branches": "; ".join(
                f"branch-{branch}={age}" for branch, age in zip(ids, ages)
            )
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["branches"].split(";")]
    branch = max(entries, key=lambda entry: int(entry[1]))[0]
    return Decision(fields=case, arguments={"branch": branch})


def resolve(branch):
    return f"Flagged branch: {branch}"


_BRANCH_ACTIVITY = {
    "docs-refresh": (2, 16),
    "sample-data": (8, 43),
    "ui-polish": (13, 25),
    "chart-axis": (28, 67),
}


def branch_threshold_cases(rng, count):
    for _ in range(count):
        yield {"max_days": str(rng.randrange(0, 35))}


def branch_creation_cases(rng, count):
    for _ in range(count):
        yield {"branch": rng.choice(tuple(_BRANCH_ACTIVITY))}


def branch_rebase_cases(rng, count):
    for _ in range(count):
        yield {
            "branch": rng.choice(tuple(_BRANCH_ACTIVITY)),
            "base_branch": rng.choice(("main", "release", "preview")),
        }


def resolve_mean_inactivity(branches):
    ages = [int(entry.split("=")[1]) for entry in branches.split(";")]
    mean = f"{sum(ages) / len(ages):.2f}".rstrip("0").rstrip(".")
    return f"{mean} days"


def resolve_recent_branches(max_days):
    limit = int(max_days)
    return (
        ", ".join(
            branch
            for branch, (updated, _) in _BRANCH_ACTIVITY.items()
            if updated <= limit
        )
        or "none"
    )


def resolve_branch_creation(branch):
    return f"{_BRANCH_ACTIVITY[branch][1]} days"


def resolve_rebase_flag(branch, base_branch):
    return f"{branch} marked for rebase onto {base_branch}"


SCHEMA = Schema(
    id="source_flag_stalest_branch",
    tools=(
        Tool(
            id="source_flag_stalest_branch",
            names=(
                "flag_branch",
                "flag_stale_branch",
                "flag_branch_for_review",
                "mark_branch_for_review",
                "flag_branch_by_name",
                "mark_specified_branch",
                "flag_specified_branch",
                "mark_branch_for_attention",
                "flag_source_branch",
                "mark_branch_by_name",
            ),
            descriptions=(
                "Flag the supplied branch.",
                "Flag a branch for review.",
                "Mark the specified branch for review.",
                "Flag the branch identified by name.",
                "Mark the supplied branch for attention.",
                "Flag the given source branch.",
                "Mark a branch using its name.",
                "Flag the identified branch.",
                "Mark the named branch for review.",
                "Flag the specified branch for attention.",
            ),
            parameters=(Parameter(names=("branch", "branch_name")),),
        ),
        Tool(
            id="flag_branch_for_rebase",
            names=("flag_branch_for_rebase",),
            descriptions=(
                "Mark a branch as needing a rebase against its base branch.",
            ),
            parameters=(Parameter(("branch",)), Parameter(("base_branch",))),
        ),
        Tool(
            id="list_recently_updated_branches",
            names=("list_recently_updated_branches",),
            descriptions=("List branches updated within a specified number of days.",),
            parameters=(Parameter(("max_days",)),),
        ),
        Tool(
            id="get_branch_creation_age",
            names=("get_branch_creation_age",),
            descriptions=("Return the number of days since a branch was created.",),
            parameters=(Parameter(("branch",)),),
        ),
        Tool(
            id="summarize_branch_inactivity",
            names=("summarize_branch_inactivity",),
            descriptions=(
                "Summarize average days since update for the supplied branches.",
            ),
            parameters=(Parameter(("branches",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Flag the stalest branch, defined as the one with the most days since its last update. Branch=days: {branches}.",
                            "For {branches} (branch=days since update), flag the stalest branch: the largest number of days.",
                            "In {branches}, each branch is paired with days since update. Flag the largest age.",
                            "Flag the branch with the most days since its update in {branches} (branch=days).",
                            "Compare {branches} as branch=days since last update and flag the oldest.",
                            "Which branch in {branches} has gone longest without an update? Entries are branch=days; flag it.",
                            "Using {branches} (branch=days since update), flag the branch with the maximum days.",
                            "Find and flag the stalest branch in {branches}; the number is days since last update.",
                            "Flag the longest-unupdated branch from {branches}, formatted branch=days since update.",
                            "Select the highest age in {branches} and flag its branch; ages are days since update.",
                            "For branch=days since last update entries {branches}, flag the one with the most days.",
                            "Review {branches}: each value is days since update. Flag the branch with the greatest value.",
                        )
                    ),
                    Call("source_flag_stalest_branch"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="summarize_branch_inactivity",
            traces=(
                (
                    User(
                        (
                            "Branch ages since last update are {branches} (branch=days). What is the average age? Round to two decimal places if needed.",
                            "For this branch activity report, average the days since update across {branches}. Give the mean in days to at most two decimals.",
                        )
                    ),
                    Call("summarize_branch_inactivity"),
                    Assistant(
                        (
                            "Mean inactivity: {result}.",
                            "The branches average {result} since their last update.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="list_recently_updated_branches",
            traces=(
                (
                    User(
                        (
                            "In the sample branch registry, which branches were updated at most {max_days} days ago?",
                            "List branches from the sample repository whose last updates fall within the past {max_days} days, including the cutoff.",
                        )
                    ),
                    Call("list_recently_updated_branches"),
                    Assistant(
                        (
                            "Recently updated: {result}.",
                            "Branches within the window: {result}.",
                        )
                    ),
                ),
            ),
            cases=branch_threshold_cases,
        ),
        Task(
            id="get_branch_creation_age",
            traces=(
                (
                    User(
                        (
                            "How many days ago was {branch} created in the sample repository?",
                            "Read the creation age for {branch}, not the time since it last changed.",
                        )
                    ),
                    Call("get_branch_creation_age"),
                    Assistant(
                        (
                            "Creation age: {result}.",
                            "The branch was created {result} ago.",
                        )
                    ),
                ),
            ),
            cases=branch_creation_cases,
        ),
        Task(
            id="flag_branch_for_rebase",
            traces=(
                (
                    User(
                        (
                            "Mark sample branch {branch} as needing to be rebased onto {base_branch}; do not perform the rebase.",
                            "In the sample review queue, note that {branch} needs rebasing against base branch {base_branch}.",
                        )
                    ),
                    Call("flag_branch_for_rebase"),
                    Assistant(("{result}.", "Review queue: {result}.")),
                ),
            ),
            cases=branch_rebase_cases,
        ),
    ),
)


SIMULATIONS = {
    "source_flag_stalest_branch": (prepare, resolve),
    "summarize_branch_inactivity": (direct_case, resolve_mean_inactivity),
    "list_recently_updated_branches": (direct_case, resolve_recent_branches),
    "get_branch_creation_age": (direct_case, resolve_branch_creation),
    "flag_branch_for_rebase": (direct_case, resolve_rebase_flag),
}
