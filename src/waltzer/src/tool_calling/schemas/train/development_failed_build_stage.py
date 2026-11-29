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
        stages = rng.sample(
            ["compile", "package", "unit-tests", "integration-tests", "deploy", "lint"],
            3,
        )
        statuses = ["passed", "passed", "failed"]
        rng.shuffle(statuses)
        yield {
            "report": "; ".join(
                f"{stage}={status}" for stage, status in zip(stages, statuses)
            )
        }


def prepare(*, task_id, case):
    entries = (entry.strip().split("=") for entry in case["report"].split(";"))
    return Decision(
        fields=case,
        arguments={
            "stage": next(stage for stage, status in entries if status == "failed")
        },
    )


def resolve(stage):
    return f"Inspected build stage: {stage}"


STAGE_TIMEOUTS = {
    "compile": 12,
    "package": 6,
    "unit-tests": 10,
    "integration-tests": 25,
    "deploy": 15,
    "lint": 4,
}
BUILD_ARTIFACTS = {
    "B-147": ("sample-app.tar.gz", "checksums.txt"),
    "B-183": ("lint-summary.json",),
    "B-216": ("unit-results.xml", "coverage.xml"),
    "B-241": ("sample-app.whl", "release-notes.txt", "checksums.txt"),
}
PIPELINE_DEPENDENCIES = {
    "release": {
        "compile": (),
        "unit-tests": ("compile",),
        "package": ("unit-tests", "lint"),
        "deploy": ("package", "integration-tests"),
    },
    "check": {
        "lint": (),
        "unit-tests": ("lint",),
        "integration-tests": ("compile", "unit-tests"),
    },
}


def timeout_cases(rng, count):
    for case in cases(rng, count):
        stages = [item.split("=")[0] for item in case["report"].split("; ")]
        yield {**case, "stage_id": rng.choice(stages)}


def prepare_timeout(*, task_id, case):
    return Decision(fields=case, arguments={"stage_id": case["stage_id"]})


def resolve_timeout(stage_id):
    return f"{STAGE_TIMEOUTS[stage_id]} minutes"


def artifact_cases(rng, count):
    for _ in range(count):
        yield {"build_id": rng.choice(tuple(BUILD_ARTIFACTS))}


def resolve_artifacts(build_id):
    return ", ".join(BUILD_ARTIFACTS[build_id])


def outcome_cases(rng, count):
    for _ in range(count):
        stages = rng.sample(tuple(STAGE_TIMEOUTS), rng.randint(3, 6))
        yield {
            "report": "; ".join(
                f"{stage}={rng.choice(('passed', 'failed', 'skipped'))}"
                for stage in stages
            )
        }


def resolve_outcomes(report):
    statuses = [entry.split("=")[1] for entry in report.split("; ")]
    return ", ".join(
        f"{status}: {statuses.count(status)}"
        for status in ("passed", "failed", "skipped")
    )


def dependency_cases(rng, count):
    for _ in range(count):
        pipeline = rng.choice(tuple(PIPELINE_DEPENDENCIES))
        yield {
            "pipeline_id": pipeline,
            "stage_id": rng.choice(tuple(PIPELINE_DEPENDENCIES[pipeline])),
        }


def resolve_dependencies(pipeline_id, stage_id):
    return ", ".join(PIPELINE_DEPENDENCIES[pipeline_id][stage_id]) or "none"


SCHEMA = Schema(
    id="development_inspect_failed_build_stage",
    tools=(
        Tool(
            id="development_inspect_failed_build_stage",
            names=(
                "inspect_build_stage",
                "view_build_stage",
                "inspect_stage",
                "view_stage",
                "inspect_build_step",
                "view_build_step",
                "open_build_stage",
                "examine_build_stage",
                "inspect_stage_by_id",
                "get_build_stage_inspection",
            ),
            descriptions=(
                "Inspect the supplied build stage.",
                "View a build stage.",
                "Inspect the specified build stage.",
                "View the supplied build stage by ID.",
                "Inspect a build stage identified by the supplied ID.",
                "View the given build step.",
                "Open the specified build stage for inspection.",
                "Examine the provided build stage.",
                "Inspect a build stage by its identifier.",
                "Get an inspection of the supplied build stage.",
            ),
            parameters=(Parameter(names=("stage", "stage_id")),),
        ),
        Tool(
            id="read_build_stage_timeout",
            names=("read_build_stage_timeout",),
            descriptions=("Return the configured timeout for a build stage.",),
            parameters=(Parameter(("stage_id",)),),
        ),
        Tool(
            id="list_build_artifact_names",
            names=("list_build_artifact_names",),
            descriptions=("List published artifact names for a sample build run.",),
            parameters=(Parameter(("build_id",)),),
        ),
        Tool(
            id="summarize_build_report_states",
            names=("summarize_build_report_states",),
            descriptions=(
                "Count stages by outcome without identifying individual stages.",
            ),
            parameters=(Parameter(("report",)),),
        ),
        Tool(
            id="lookup_build_stage_dependencies",
            names=("lookup_build_stage_dependencies",),
            descriptions=("Show the prerequisites declared for a stage.",),
            parameters=(
                Parameter(("pipeline_id",)),
                Parameter(("stage_id",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="inspect",
            traces=(
                (
                    User(
                        (
                            "Inspect the failed build stage. Report stage=status: {report}.",
                            "In build report {report} (stage=status), inspect the failed stage.",
                            "Find and inspect the failed stage in {report}, where entries are stage=status.",
                            "Which build stage failed? Inspect it using the stage=status report {report}.",
                            "Please inspect the failed build stage from these stage=status entries: {report}.",
                            "Using the build report {report} (stage=status), inspect the stage that failed.",
                            "Identify the failed stage in {report} and inspect it; entries are stage=status.",
                            "The build report lists stage=status: {report}. Inspect the failure.",
                            "From {report}, a stage=status build report, open an inspection of the failed stage.",
                            "Inspect the stage marked failed in the build report {report} (stage=status).",
                            "Given these build stage statuses, inspect the failed stage: {report}. Entries are stage=status.",
                            "Use {report} (stage=status) to find and inspect the failed build stage.",
                        )
                    ),
                    Call("development_inspect_failed_build_stage"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="stage_timeout",
            traces=(
                (
                    User(
                        (
                            "The build report reads {report}. What timeout is configured for {stage_id}, regardless of its outcome?",
                            "For the stage {stage_id} in {report}, give the configured time limit rather than inspecting a failure.",
                        )
                    ),
                    Call("read_build_stage_timeout"),
                    Assistant(("Configured timeout: {result}.",)),
                ),
            ),
            cases=timeout_cases,
        ),
        Task(
            id="artifact_names",
            traces=(
                (
                    User(
                        (
                            "What filenames did the sample build {build_id} publish?",
                            "Give the artifact names listed for run {build_id} in the build ledger.",
                        )
                    ),
                    Call("list_build_artifact_names"),
                    Assistant(("Published artifacts: {result}.",)),
                ),
            ),
            cases=artifact_cases,
        ),
        Task(
            id="outcome_counts",
            traces=(
                (
                    User(
                        (
                            "The stage report is {report}. How many passed, failed, and skipped?",
                            "Tally each outcome in {report}; show counts only and do not name the stages.",
                        )
                    ),
                    Call("summarize_build_report_states"),
                    Assistant(("Outcome totals: {result}.",)),
                ),
            ),
            cases=outcome_cases,
        ),
        Task(
            id="stage_dependencies",
            traces=(
                (
                    User(
                        (
                            "Which stages does {stage_id} directly depend on in the sample {pipeline_id} pipeline?",
                            "Look up the declared prerequisites for stage {stage_id} under pipeline {pipeline_id}.",
                        )
                    ),
                    Call("lookup_build_stage_dependencies"),
                    Assistant(("Required stages: {result}.",)),
                ),
            ),
            cases=dependency_cases,
        ),
    ),
)


SIMULATIONS = {
    "development_inspect_failed_build_stage": (prepare, resolve),
    "read_build_stage_timeout": (prepare_timeout, resolve_timeout),
    "list_build_artifact_names": (direct_case, resolve_artifacts),
    "summarize_build_report_states": (direct_case, resolve_outcomes),
    "lookup_build_stage_dependencies": (direct_case, resolve_dependencies),
}
