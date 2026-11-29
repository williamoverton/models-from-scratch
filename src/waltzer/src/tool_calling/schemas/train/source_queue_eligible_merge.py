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
        statuses = [
            ("approved", "passed"),
            ("pending", "passed"),
            ("approved", "failed"),
        ]
        rng.shuffle(statuses)
        yield {
            "changes": "; ".join(
                f"C-{change}={review},{tests}"
                for change, (review, tests) in zip(ids, statuses)
            )
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["changes"].split(";")]
    change = next(change for change, status in entries if status == "approved,passed")
    return Decision(fields=case, arguments={"change": change})


def resolve(change):
    return f"Queued merge for change: {change}"


def approved_cases(rng, count):
    for i in range(count):
        if i % 3 == 0:
            yield next(cases(rng, 1))
            continue
        ids = rng.sample(range(100, 999), 3)
        statuses = [
            (rng.choice(("approved", "pending")), rng.choice(("passed", "failed")))
            for _ in ids
        ]
        yield {
            "changes": "; ".join(
                f"C-{change}={review},{tests}"
                for change, (review, tests) in zip(ids, statuses)
            )
        }


def resolve_approved(changes):
    entries = [entry.split("=") for entry in changes.split("; ")]
    return (
        ", ".join(
            change for change, status in entries if status.split(",")[0] == "approved"
        )
        or "none"
    )


_MERGE_QUEUES = {
    "main": ("C-115", "C-123", "C-158", "C-202"),
    "develop": ("C-104", "C-110"),
    "release/2.0": (),
    "release/2.1": ("C-127", "C-133", "C-145"),
}
_PREVIEW_TARGETS = {
    "C-119": "main",
    "C-172": "develop",
    "C-220": "release/2.0",
    "C-151": "release/2.1",
    "C-168": "main",
}


def queue_position_cases(rng, count):
    for _ in range(count):
        yield {"change": rng.choice(tuple(_PREVIEW_TARGETS))}


def resolve_queue_position(change):
    target = _PREVIEW_TARGETS[change]
    return f"position {len(_MERGE_QUEUES[target]) + 1} on {target}"


def queue_size_cases(rng, count):
    for _ in range(count):
        yield {"target_branch": rng.choice(tuple(_MERGE_QUEUES))}


def resolve_queue_size(target_branch):
    return str(len(_MERGE_QUEUES[target_branch]))


SCHEMA = Schema(
    id="source_queue_eligible_merge",
    tools=(
        Tool(
            id="source_queue_eligible_merge",
            names=(
                "queue_merge",
                "enqueue_merge",
                "queue_change_for_merge",
                "enqueue_change_for_merge",
                "add_change_to_merge_queue",
                "queue_merge_for_change",
                "enqueue_change_merge",
                "submit_change_to_merge_queue",
                "place_change_in_merge_queue",
                "queue_specified_change_merge",
            ),
            descriptions=(
                "Queue the supplied change for merge.",
                "Enqueue a change for merge.",
                "Add the specified change to the merge queue.",
                "Queue a merge for the identified change.",
                "Place a change in the merge queue.",
                "Enqueue the supplied change for merging.",
                "Submit the specified change to the merge queue.",
                "Queue the given change ID for merge.",
                "Add the identified change to the queue for merging.",
                "Enqueue a merge for the supplied change.",
            ),
            parameters=(Parameter(names=("change", "change_id")),),
        ),
        Tool(
            id="preview_merge_order",
            names=("preview_merge_order",),
            descriptions=(
                "Show where a change would fall in the merge queue without adding it.",
            ),
            parameters=(Parameter(("change",)),),
        ),
        Tool(
            id="record_test_attestation",
            names=("record_test_attestation",),
            descriptions=(
                "Record a test result on a change without changing queue membership.",
            ),
            parameters=(Parameter(("change",)), Parameter(("test_result",))),
        ),
        Tool(
            id="list_review_approved_changes",
            names=("list_review_approved_changes",),
            descriptions=("Filter the supplied changes by review approval alone.",),
            parameters=(Parameter(("changes",)),),
        ),
        Tool(
            id="get_pending_merge_size",
            names=("get_pending_merge_size",),
            descriptions=(
                "Count the entries already in the merge queue for the target branch.",
            ),
            parameters=(Parameter(("target_branch",)),),
        ),
    ),
    tasks=(
        Task(
            id="queue",
            traces=(
                (
                    User(
                        (
                            "Queue the change that has an approved review AND passed tests. Entries are change ID=review,test: {changes}.",
                            "Among {changes} (change ID=review,test), queue the one with review approved and tests passed.",
                            "From {changes}, formatted ID=review,test, queue the change with approved review and passed tests.",
                            "Queue the eligible merge in {changes}: eligibility requires approved review and passed tests; entries are ID=review,test.",
                            "Find the change in {changes} with both review approved and tests passed, and queue it. Format: ID=review,test.",
                            "Using {changes} (ID=review,test), queue only the change that is approved and has passed tests.",
                            "Which change in {changes} has an approved review and passed tests? Queue it; format is ID=review,test.",
                            "Check {changes} as ID=review,test and queue the change meeting both approved and passed.",
                            "Add to the merge queue the approved, test-passing change in {changes}; entries are ID=review,test.",
                            "Queue the change satisfying review=approved and tests=passed in {changes}, whose entries are ID=review,test.",
                            "For {changes} (change ID=review,test), enqueue the change only if its review is approved and tests passed.",
                            "Identify and queue the merge-ready change in {changes}: approved review AND passed tests, in ID=review,test format.",
                        )
                    ),
                    Call("source_queue_eligible_merge"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="approved",
            traces=(
                (
                    User(
                        (
                            "Which changes already have review approval, regardless of whether tests passed? Entries: {changes} (ID=review,test). Don’t queue anything.",
                            "List the IDs with approved reviews in {changes}, where each entry is ID=review,test. Keep approvals even when the test outcome is failed.",
                        )
                    ),
                    Call("list_review_approved_changes"),
                    Assistant(
                        (
                            "Review-approved changes: {result}.",
                            "Approved by review alone: {result}.",
                        )
                    ),
                ),
            ),
            cases=approved_cases,
        ),
        Task(
            id="queue_position",
            traces=(
                (
                    User(
                        (
                            "If sample change {change} were added now, where would it go in the merge queue? Don’t enqueue it.",
                            "Preview the branch and position that {change} would get at the back of its sample merge queue. Make no changes.",
                        )
                    ),
                    Call("preview_merge_order"),
                    Assistant(
                        (
                            "Projected placement: {result}.",
                            "It would be assigned {result}.",
                        )
                    ),
                ),
            ),
            cases=queue_position_cases,
        ),
        Task(
            id="queue_size",
            traces=(
                (
                    User(
                        (
                            "How many changes are already waiting in the sample merge queue for {target_branch}?",
                            "Give the number of queued entries on {target_branch}, without adding anything to the queue.",
                        )
                    ),
                    Call("get_pending_merge_size"),
                    Assistant(
                        (
                            "Pending entries: {result}.",
                            "There are {result} entries in the merge queue.",
                        )
                    ),
                ),
            ),
            cases=queue_size_cases,
        ),
    ),
)


SIMULATIONS = {
    "source_queue_eligible_merge": (prepare, resolve),
    "list_review_approved_changes": (direct_case, resolve_approved),
    "preview_merge_order": (direct_case, resolve_queue_position),
    "get_pending_merge_size": (direct_case, resolve_queue_size),
}
