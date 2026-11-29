from datetime import date as Date, timedelta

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
        pairs = rng.sample(
            [
                ("src/auth.py", "reviewer-identity"),
                ("src/pay.py", "reviewer-payments"),
                ("src/find.py", "reviewer-search"),
                ("docs/api.md", "reviewer-docs"),
                ("infra/build.yml", "reviewer-platform"),
                ("src/cart.py", "reviewer-commerce"),
            ],
            3,
        )
        yield {
            "mapping": "; ".join(f"{path}={reviewer}" for path, reviewer in pairs),
            "path": rng.choice(pairs)[0],
            "change": f"C-{rng.randrange(100, 1000)}",
        }


def prepare(*, task_id, case):
    mapping = dict(entry.strip().split("=") for entry in case["mapping"].split(";"))
    return Decision(
        fields=case,
        arguments={"change": case["change"], "reviewer": mapping[case["path"]]},
    )


def resolve(change, reviewer):
    return f"Requested review from {reviewer} for {change}"


_REVIEW_WINDOWS = {
    "reviewer-identity": ("09:00–10:00", "14:30–15:15"),
    "reviewer-payments": ("11:30–12:00", "15:00–16:00"),
    "reviewer-search": ("10:15–11:00", "16:00–16:45"),
    "reviewer-docs": ("08:30–09:00", "13:00–14:00"),
    "reviewer-platform": ("10:00–10:30", "12:30–13:00"),
    "reviewer-commerce": ("11:00–12:00", "14:00–15:00"),
}


def availability_cases(rng, count):
    for case in cases(rng, count):
        day = Date(2026, 7, 1) + timedelta(days=rng.randrange(31))
        yield {
            "path": case["path"],
            "mapping": case["mapping"],
            "date": day.isoformat(),
        }


def prepare_availability(*, task_id, case):
    mapping = dict(entry.split("=") for entry in case["mapping"].split("; "))
    return Decision(
        fields=case, arguments={"reviewer": mapping[case["path"]], "date": case["date"]}
    )


def resolve_availability(reviewer, date):
    weekday = Date.fromisoformat(date).weekday()
    if weekday >= 5:
        return f"no review window for {reviewer} on {date}"
    window = _REVIEW_WINDOWS[reviewer][weekday % 2]
    return f"{reviewer}, {window} on {date}"


_DIRECTORY_OWNERS = {
    "src": "Product Engineering",
    "docs": "Publications",
    "infra": "Build Operations",
}


def owner_cases(rng, count):
    for case in cases(rng, count):
        yield {"path": case["path"]}


def resolve_owner(path):
    return _DIRECTORY_OWNERS[path.split("/", 1)[0]]


_ASSIGNED_REVIEWERS = {
    "C-104": ("reviewer-docs", "reviewer-search"),
    "C-128": ("reviewer-commerce",),
    "C-137": (),
    "C-156": ("reviewer-payments", "reviewer-commerce"),
    "C-170": ("reviewer-platform",),
}


def assigned_cases(rng, count):
    for _ in range(count):
        yield {"change": rng.choice(tuple(_ASSIGNED_REVIEWERS))}


def resolve_assigned(change):
    return ", ".join(_ASSIGNED_REVIEWERS[change]) or "none"


SCHEMA = Schema(
    id="source_request_path_reviewer",
    tools=(
        Tool(
            id="source_request_path_reviewer",
            names=(
                "request_review",
                "request_change_review",
                "request_reviewer",
                "request_review_for_change",
                "request_change_reviewer",
                "ask_reviewer_for_review",
                "send_review_request",
                "request_review_from_reviewer",
                "request_named_reviewer",
                "request_reviewer_for_change",
            ),
            descriptions=(
                "Request a reviewer for a change.",
                "Request review of a change from a reviewer.",
                "Ask the specified reviewer to review a change.",
                "Send a review request for a change to a reviewer.",
                "Request a named reviewer for the supplied change.",
                "Request review from the identified reviewer.",
                "Ask a reviewer to inspect the specified change.",
                "Send the specified reviewer a change review request.",
                "Request a change review using reviewer and change IDs.",
                "Request the given reviewer for the identified change.",
            ),
            parameters=(
                Parameter(names=("change", "change_id")),
                Parameter(names=("reviewer", "reviewer_id")),
            ),
        ),
        Tool(
            id="lookup_path_owner",
            names=("lookup_path_owner",),
            descriptions=(
                "Look up the directory owner for a file without requesting review.",
            ),
            parameters=(Parameter(("path",)),),
        ),
        Tool(
            id="add_review_observer",
            names=("add_review_observer",),
            descriptions=(
                "Subscribe a person to review updates without assigning them as reviewer.",
            ),
            parameters=(Parameter(("change",)), Parameter(("observer",))),
        ),
        Tool(
            id="list_change_reviewers",
            names=("list_change_reviewers",),
            descriptions=("List reviewers already assigned to a specific change.",),
            parameters=(Parameter(("change",)),),
        ),
        Tool(
            id="preview_reviewer_availability",
            names=("preview_reviewer_availability",),
            descriptions=("Look up a reviewer's next available review window.",),
            parameters=(Parameter(("reviewer",)), Parameter(("date",))),
        ),
    ),
    tasks=(
        Task(
            id="request",
            traces=(
                (
                    User(
                        (
                            "Change {change} modifies {path}. Request review from its reviewer using the path=reviewer mapping: {mapping}.",
                            "Using path=reviewer pairs {mapping}, request the mapped reviewer for {change}, which modifies {path}.",
                            "For {change}, request review from the reviewer mapped to {path} in {mapping} (path=reviewer).",
                            "Find {path} in the path=reviewer mapping {mapping}, then request that reviewer for {change}.",
                            "Request a review of {change} from the owner of {path} according to path=reviewer pairs {mapping}.",
                            "The modified path is {path} in change {change}; request its reviewer from {mapping} (path=reviewer).",
                            "Use {mapping} as path=reviewer entries to request the reviewer for {path} on {change}.",
                            "Who reviews {path} in {mapping}? Request that reviewer for change {change}; pairs are path=reviewer.",
                            "Match {path} to its reviewer in {mapping} (path=reviewer), and request review for {change}.",
                            "Please request review for {change} from the reviewer assigned to {path} in path=reviewer mapping {mapping}.",
                            "Change {change} touches {path}; using {mapping} as path=reviewer pairs, request its mapped reviewer.",
                            "Look up {path} in {mapping} (path=reviewer) and send a review request for {change} to that reviewer.",
                        )
                    ),
                    Call("source_request_path_reviewer"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="availability",
            traces=(
                (
                    User(
                        (
                            "Use these path=reviewer pairs: {mapping}. What is the next free window on {date} for the reviewer of {path}? Don’t send a request.",
                            "Find the reviewer mapped to {path} in {mapping}, then check when they can review on {date}. Do not book the time.",
                        )
                    ),
                    Call("preview_reviewer_availability"),
                    Assistant(
                        (
                            "Availability: {result}.",
                            "The sample schedule shows {result}.",
                        )
                    ),
                ),
            ),
            cases=availability_cases,
        ),
        Task(
            id="owner",
            traces=(
                (
                    User(
                        (
                            "Which team owns the directory containing {path} in the sample tree? Don’t assign a reviewer.",
                            "For file {path}, give the owner of its directory, not the person assigned to review the change.",
                        )
                    ),
                    Call("lookup_path_owner"),
                    Assistant(
                        (
                            "Directory owner: {result}.",
                            "The directory belongs to {result}.",
                        )
                    ),
                ),
            ),
            cases=owner_cases,
        ),
        Task(
            id="assigned",
            traces=(
                (
                    User(
                        (
                            "Who is already assigned to review sample change {change}? Do not contact anyone.",
                            "List the reviewers currently assigned to {change}; do not add a new reviewer.",
                        )
                    ),
                    Call("list_change_reviewers"),
                    Assistant(
                        (
                            "Assigned reviewers: {result}.",
                            "The review register shows {result}.",
                        )
                    ),
                ),
            ),
            cases=assigned_cases,
        ),
    ),
)


SIMULATIONS = {
    "source_request_path_reviewer": (prepare, resolve),
    "preview_reviewer_availability": (prepare_availability, resolve_availability),
    "lookup_path_owner": (direct_case, resolve_owner),
    "list_change_reviewers": (direct_case, resolve_assigned),
}
