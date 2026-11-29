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
        targets = rng.sample(
            ("node-a", "node-b", "node-c", "node-d", "node-e", "node-f"), 3
        )
        version = rng.randint(2, 9)
        chosen = rng.randrange(3)
        rows = []
        for i, target in enumerate(targets):
            if i == chosen:
                rows.append((target, version, "healthy"))
            elif rng.choice((True, False)):
                rows.append((target, version, "unhealthy"))
            else:
                rows.append(
                    (
                        target,
                        version + rng.choice((-1, 1)),
                        rng.choice(("healthy", "unhealthy")),
                    )
                )
        yield {
            "rows": rows,
            "version": str(version),
            "targets": "; ".join(
                f"{target}: version {v}, {health}" for target, v, health in rows
            ),
        }


def prepare(*, task_id, case):
    target = next(
        target
        for target, version, health in case["rows"]
        if version == int(case["version"]) and health == "healthy"
    )
    return Decision(fields=case, arguments={"target": target})


def resolve(target):
    return f"Deployment requested for target: {target}."


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


RELEASE_NOTES = {
    "2": "Adds a run summary",
    "3": "Clarifies job labels",
    "4": "Adds queue wait metrics",
    "5": "Adds a cleaner report export",
    "6": "Improves date filters",
    "7": "Adds a cache activity panel",
    "8": "Adds daily summaries",
    "9": "Improves chart labels",
}
TARGET_CONTEXT = {
    "node-a": "reporting",
    "node-b": "batch",
    "node-c": "search",
    "node-d": "preview",
    "node-e": "catalog",
    "node-f": "notifications",
}
ROLLOUT_HISTORY = {
    "node-a": "v4 on 2026-03-09; v5 on 2026-04-02",
    "node-b": "v3 on 2026-02-11; v5 on 2026-04-07",
    "node-c": "v3 on 2026-02-13; v4 on 2026-03-17",
    "node-d": "v5 on 2026-04-10; v6 on 2026-05-21",
    "node-e": "v2 on 2026-02-02; v3 on 2026-03-01",
    "node-f": "v4 on 2026-03-12; v6 on 2026-05-28",
}
ARTIFACT_SIGNATURES = {
    "sample-release-142": "verified",
    "sample-release-188": "missing signature",
    "sample-release-205": "verification failed",
    "sample-release-271": "verified",
}


def prepare_notes(*, task_id, case):
    target = next(
        target
        for target, version, health in case["rows"]
        if version == int(case["version"]) and health == "healthy"
    )
    return Decision(
        fields=case, arguments={"version": case["version"], "target_id": target}
    )


def resolve_notes(version, target_id):
    return f"{target_id} (v{version}, {TARGET_CONTEXT[target_id]}): {RELEASE_NOTES[version]}"


def rollout_cases(rng, count):
    for _ in range(count):
        yield {"target_id": rng.choice(tuple(ROLLOUT_HISTORY))}


def resolve_rollout(target_id):
    return ROLLOUT_HISTORY[target_id]


def signature_cases(rng, count):
    for _ in range(count):
        yield {"artifact_id": rng.choice(tuple(ARTIFACT_SIGNATURES))}


def resolve_signature(artifact_id):
    return ARTIFACT_SIGNATURES[artifact_id]


def version_count_cases(rng, count):
    for case in cases(rng, count):
        yield {key: case[key] for key in ("targets", "version")}


def resolve_version_count(targets, version):
    return str(
        sum(
            row.split(": ")[1].split(",")[0] == f"version {version}"
            for row in targets.split("; ")
        )
    )


SCHEMA = Schema(
    id="operations_deploy_target",
    tools=(
        Tool(
            id="operations_deploy_target",
            names=(
                "deploy_to_target",
                "request_target_deployment",
                "submit_target_deployment",
                "record_target_deployment_request",
                "request_deployment_for_target",
                "queue_target_deployment",
                "initiate_target_deployment_request",
                "create_target_deployment_request",
                "register_deployment_for_target",
                "submit_deployment_to_target",
            ),
            descriptions=(
                "Request a simulated deployment to a target.",
                "Record a deployment request for a target.",
                "Submit a simulated deployment request for the specified target.",
                "Register a deployment request using the chosen target ID.",
                "Request deployment to the selected target, without performing a real deployment.",
                "Record the selected target for a simulated deployment.",
                "Create a deployment request addressed to the given target.",
                "Submit the chosen target as a simulated deployment request.",
                "Register a simulated request to deploy to the specified target.",
                "Record a request to deploy to the target identified by ID.",
            ),
            parameters=(Parameter(names=("target", "target_id")),),
        ),
        Tool(
            id="preview_target_release_notes",
            names=("preview_target_release_notes",),
            descriptions=(
                "Render release notes for a target version without requesting deployment.",
            ),
            parameters=(Parameter(("version",)), Parameter(("target_id",))),
        ),
        Tool(
            id="read_target_rollout_history",
            names=("read_target_rollout_history",),
            descriptions=(
                "Read the previous rollout records for a target environment.",
            ),
            parameters=(Parameter(("target_id",)),),
        ),
        Tool(
            id="check_release_artifact_signature",
            names=("check_release_artifact_signature",),
            descriptions=(
                "Read the signature verification status of a release artifact.",
            ),
            parameters=(Parameter(("artifact_id",)),),
        ),
        Tool(
            id="count_targets_on_version",
            names=("count_targets_on_version",),
            descriptions=(
                "Count targets on a version without evaluating health or requesting deployment.",
            ),
            parameters=(Parameter(("targets",)), Parameter(("version",))),
        ),
    ),
    tasks=(
        Task(
            id="deploy",
            traces=(
                (
                    User(
                        (
                            "Deploy to the target that is healthy and currently runs version {version}: {targets}.",
                            "Request deployment to the target meeting both conditions, healthy and version {version}. Targets: {targets}.",
                            "Submit a simulated deployment request to the healthy target running version {version}: {targets}.",
                            "From {targets}, request deployment to the healthy target currently on version {version}.",
                            "Find the target that is both healthy and running version {version}, then request its deployment: {targets}.",
                            "Targets: {targets}. Record a deployment request for the healthy one on version {version}.",
                            "Please choose the healthy version {version} target in {targets} and request a simulated deployment.",
                            "Which target in {targets} is healthy and runs version {version}? Request deployment to it.",
                            "Register a deployment request for the target matching health=healthy and version {version}: {targets}.",
                            "Among {targets}, deploy to the target whose current version is {version} and whose health is healthy.",
                            "Request a simulated deployment to the healthy node running version {version} from this list: {targets}.",
                            "Select the target with both healthy status and version {version} in {targets}, and submit a deployment request.",
                        )
                    ),
                    Call("operations_deploy_target"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="notes",
            traces=(
                (
                    User(
                        (
                            "Targets: {targets}. Preview the v{version} release notes for the healthy target already on that version. Do not request a rollout.",
                            "From {targets}, find the healthy node running version {version} and show its release notes only. Do not deploy.",
                        )
                    ),
                    Call("preview_target_release_notes"),
                    Assistant(("Release notes — {result}.", "Preview: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="rollout",
            traces=(
                (
                    User(
                        (
                            "What rollouts previously took place on sample target {target_id}? Give the versions and dates.",
                            "Read the rollout history for {target_id}; do not request another rollout.",
                        )
                    ),
                    Call("read_target_rollout_history"),
                    Assistant(("Previous rollouts: {result}.",)),
                ),
            ),
            cases=rollout_cases,
        ),
        Task(
            id="signature",
            traces=(
                (
                    User(
                        (
                            "What is the recorded signature verification outcome for the sample artifact {artifact_id}?",
                            "Check the sample release log for the signature status of {artifact_id}. Do not deploy anything.",
                        )
                    ),
                    Call("check_release_artifact_signature"),
                    Assistant(("Signature status: {result}.",)),
                ),
            ),
            cases=signature_cases,
        ),
        Task(
            id="version_count",
            traces=(
                (
                    User(
                        (
                            "Of {targets}, how many targets are already on version {version}, regardless of health?",
                            "Count the targets in {targets} running v{version}. Do not choose a target or request a deployment.",
                        )
                    ),
                    Call("count_targets_on_version"),
                    Assistant(("{result} targets.",)),
                ),
            ),
            cases=version_count_cases,
        ),
    ),
)


SIMULATIONS = {
    "operations_deploy_target": (prepare, resolve),
    "preview_target_release_notes": (prepare_notes, resolve_notes),
    "read_target_rollout_history": (prepare_case, resolve_rollout),
    "check_release_artifact_signature": (prepare_case, resolve_signature),
    "count_targets_on_version": (prepare_case, resolve_version_count),
}
