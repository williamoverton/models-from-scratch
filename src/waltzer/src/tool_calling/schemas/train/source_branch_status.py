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


STATUSES = {
    "feature-auth": "open",
    "fix-cache": "merged",
    "feature-search": "open",
    "fix-login": "closed",
    "feature-billing": "merged",
    "fix-build": "open",
}


def cases(rng, count):
    for _ in range(count):
        branches = rng.sample(tuple(STATUSES), 3)
        yield {"branches": ", ".join(branches), "branch": rng.choice(branches)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"branch": case["branch"]})


def resolve(branch):
    return f"{branch}: {STATUSES[branch]}"


_BRANCH_DETAILS = {
    "feature-auth": ("e4aa9d2", "main", ("passed", "failed", "passed", "passed")),
    "fix-cache": ("2b76f84", "release/2.1", ("passed", "passed", "failed")),
    "feature-search": ("d84af29", "main", ("failed", "passed", "passed", "failed")),
    "fix-login": ("6f9c4b1", "release/2.0", ("failed", "failed")),
    "feature-billing": ("b5595ef", "develop", ("passed", "passed", "passed")),
    "fix-build": ("c53ef08", "develop", ("passed", "failed", "failed", "passed")),
}


def branch_detail_cases(rng, count):
    for _ in range(count):
        yield {"branch": rng.choice(tuple(_BRANCH_DETAILS))}


def resolve_head(branch):
    return _BRANCH_DETAILS[branch][0]


def resolve_base(branch):
    return _BRANCH_DETAILS[branch][1]


def builds_cases(rng, count):
    for case in branch_detail_cases(rng, count):
        yield {**case, "build_limit": str(rng.randint(1, 4))}


def resolve_builds(branch, build_limit):
    return ", ".join(_BRANCH_DETAILS[branch][2][: int(build_limit)])


_PROTECTED_BRANCHES = {"feature-auth", "fix-login", "feature-billing"}


def resolve_push_protection(branch):
    return "yes" if branch in _PROTECTED_BRANCHES else "no"


SCHEMA = Schema(
    id="source_branch_status_lookup",
    tools=(
        Tool(
            id="source_branch_status_lookup",
            names=(
                "get_branch_status",
                "lookup_branch_status",
                "find_branch_status",
                "retrieve_branch_status",
                "read_branch_status",
                "get_registered_branch_status",
                "lookup_registered_branch",
                "check_sample_branch_status",
                "find_status_for_branch",
                "get_sample_branch_status",
            ),
            descriptions=(
                "Look up branch status in the sample registry.",
                "Find a branch status in the sample registry.",
                "Retrieve the registered status of a branch.",
                "Check a branch status in the sample registry.",
                "Get the sample registry status for a named branch.",
                "Read the status of the specified sample branch.",
                "Find the status registered for a branch.",
                "Look up the sample status of a branch by name.",
                "Return the registered status of the supplied branch.",
                "Retrieve a branch status from the sample registry.",
            ),
            parameters=(Parameter(names=("branch", "branch_name")),),
        ),
        Tool(
            id="get_branch_head",
            names=("get_branch_head",),
            descriptions=("Return the commit identifier at the head of the branch.",),
            parameters=(Parameter(("branch",)),),
        ),
        Tool(
            id="check_branch_protection",
            names=("check_branch_protection",),
            descriptions=(
                "Report whether a branch is protected against direct pushes.",
            ),
            parameters=(Parameter(("branch",)),),
        ),
        Tool(
            id="find_branch_base",
            names=("find_branch_base",),
            descriptions=("Return the branch from which a named branch was created.",),
            parameters=(Parameter(("branch",)),),
        ),
        Tool(
            id="list_branch_builds",
            names=("list_branch_builds",),
            descriptions=("Fetch recent build outcomes for a named branch.",),
            parameters=(Parameter(("branch",)), Parameter(("build_limit",))),
        ),
    ),
    tasks=(
        Task(
            id="status",
            traces=(
                (
                    User(
                        (
                            "Branches: {branches}. Look up the status of {branch} in the sample registry.",
                            "From {branches}, look up the registered status for {branch}.",
                            "For branches {branches}, retrieve {branch} status from the sample registry.",
                            "Check the sample registry status of {branch}; the branches are {branches}.",
                            "Among {branches}, what status does the sample registry give {branch}?",
                            "Find the registered status of {branch} from the sample registry. Branches: {branches}.",
                            "Given {branches}, read the sample registry status for {branch}.",
                            "Consult the sample registry for {branch} in this branch list: {branches}.",
                            "Return the sample registry status of {branch} from {branches}.",
                            "Which status is registered for {branch} in the sample registry? Branches: {branches}.",
                            "Look up {branch} in the sample registry, using the listed branches {branches}.",
                            "For {branch}, get its registered status in the sample registry; branch list: {branches}.",
                        )
                    ),
                    Call("source_branch_status_lookup"),
                    Assistant(("Status: {result}.", "The registry lists {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="head",
            traces=(
                (
                    User(
                        (
                            "What commit is at the tip of sample branch {branch}?",
                            "Give me the current head commit ID recorded for {branch}, not the branch status.",
                        )
                    ),
                    Call("get_branch_head"),
                    Assistant(
                        ("Head commit: {result}.", "The branch points to {result}.")
                    ),
                ),
            ),
            cases=branch_detail_cases,
        ),
        Task(
            id="base",
            traces=(
                (
                    User(
                        (
                            "Which branch was sample branch {branch} originally created from?",
                            "Look up the parent branch of {branch} in the sample branch register.",
                        )
                    ),
                    Call("find_branch_base"),
                    Assistant(
                        ("Base branch: {result}.", "It was created from {result}.")
                    ),
                ),
            ),
            cases=branch_detail_cases,
        ),
        Task(
            id="builds",
            traces=(
                (
                    User(
                        (
                            "For sample branch {branch}, show the last {build_limit} build outcomes, newest first. Return fewer if that is all the history holds.",
                            "List up to {build_limit} recent build results for {branch}, beginning with the latest.",
                        )
                    ),
                    Call("list_branch_builds"),
                    Assistant(
                        (
                            "Build outcomes: {result}.",
                            "The recent builds, newest first: {result}.",
                        )
                    ),
                ),
            ),
            cases=builds_cases,
        ),
        Task(
            id="push_protection",
            traces=(
                (
                    User(
                        (
                            "For the fictional repository policy report, is the branch {branch} marked protected against direct pushes?",
                            "Does the sample registry list direct-push protection for {branch}? Return only the recorded yes or no.",
                        )
                    ),
                    Call("check_branch_protection"),
                    Assistant(
                        (
                            "Direct-push protection: {result}.",
                            "Marked protected: {result}.",
                        )
                    ),
                ),
            ),
            cases=branch_detail_cases,
        ),
    ),
)


SIMULATIONS = {
    "source_branch_status_lookup": (prepare, resolve),
    "get_branch_head": (direct_case, resolve_head),
    "find_branch_base": (direct_case, resolve_base),
    "list_branch_builds": (direct_case, resolve_builds),
    "check_branch_protection": (direct_case, resolve_push_protection),
}
