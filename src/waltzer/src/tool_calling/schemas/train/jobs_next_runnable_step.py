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
        ids = [f"S-{ident}" for ident in rng.sample(range(100, 1000), 4)]
        complete, runnable, blocked, waiting = ids
        entries = [
            (complete, "completed", "none"),
            (runnable, "pending", complete),
            (blocked, "pending", waiting),
            (waiting, "running", "none"),
        ]
        rng.shuffle(entries)
        yield {
            "steps": "; ".join(
                f"{ident} {status} {dependency}"
                for ident, status, dependency in entries
            )
        }


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["steps"].split("; ")]
    completed = {ident for ident, status, _ in entries if status == "completed"}
    step = next(
        ident
        for ident, status, dependency in entries
        if status == "pending" and (dependency == "none" or dependency in completed)
    )
    return Decision(fields=case, arguments={"step": step})


def resolve(step):
    return f"Started step {step}"


WORKFLOW_DEPENDENCIES = {
    "S-100": (),
    "S-207": ("S-100",),
    "S-313": ("S-100",),
    "S-420": ("S-207", "S-313"),
    "S-524": ("S-420",),
    "S-619": ("S-420",),
}


def cases_dependency_diagram(rng, count):
    for _ in range(count):
        ids = [f"S-{ident}" for ident in rng.sample(range(100, 1000), 5)]
        links = [
            f"{ids[index]}={rng.choice(ids[:index])}"
            for index in range(1, rng.randint(3, len(ids)))
        ]
        rng.shuffle(links)
        yield {"dependency_links": "; ".join(links)}


def resolve_dependency_diagram(dependency_links):
    pairs = (link.split("=") for link in dependency_links.split("; "))
    return "; ".join(f"{parent} → {child}" for child, parent in pairs)


def cases_direct_dependents(rng, count):
    for _ in range(count):
        yield {"step_id": rng.choice(tuple(WORKFLOW_DEPENDENCIES))}


def resolve_direct_dependents(step_id):
    return (
        ", ".join(
            step
            for step, parents in WORKFLOW_DEPENDENCIES.items()
            if step_id in parents
        )
        or "No direct dependents"
    )


def cases_block_reason(rng, count):
    for _ in range(count):
        yield {
            "step_id": f"S-{rng.randrange(100, 1000)}",
            "block_reason": rng.choice(
                (
                    "approval is still pending",
                    "the sample report is missing",
                    "a review window has not opened",
                    "the input format is not confirmed",
                )
            ),
        }


def resolve_block_reason(step_id, block_reason):
    return f"Recorded block for {step_id}: {block_reason}"


def cases_pending_count(rng, count):
    for _ in range(count):
        yield {
            "step_statuses": ", ".join(
                rng.choices(
                    ("pending", "running", "completed", "failed"), k=rng.randint(3, 8)
                )
            )
        }


def resolve_pending_count(step_statuses):
    return str(step_statuses.split(", ").count("pending"))


SCHEMA = Schema(
    id="jobs_start_next_runnable_step",
    tools=(
        Tool(
            id="jobs_start_next_runnable_step",
            names=(
                "start_job_step",
                "run_job_step",
                "simulate_step_start",
                "start_step_by_id",
                "simulate_job_step",
                "run_selected_step",
                "start_selected_step",
                "simulate_running_step",
                "launch_job_step",
                "simulate_step_launch",
            ),
            descriptions=(
                "Simulate starting the supplied step ID.",
                "Start a job step by ID in the simulation.",
                "Simulate launching the specified job step.",
                "Run the selected step by ID in the simulation.",
                "Start the supplied step in the simulation.",
                "Simulate running a job step identified by ID.",
                "Launch the given step ID in the simulation.",
                "Simulate starting the selected job step.",
                "Start the caller-specified step by ID in the simulation.",
                "Run the specified job step as a simulation.",
            ),
            parameters=(Parameter(names=("step", "step_id")),),
        ),
        Tool(
            id="list_workflow_step_dependents",
            names=("list_workflow_step_dependents",),
            descriptions=(
                "Return the steps that depend on a given step without starting them.",
            ),
            parameters=(Parameter(("step_id",)),),
        ),
        Tool(
            id="record_step_block_reason",
            names=("record_step_block_reason",),
            descriptions=("Record why a pending step cannot proceed.",),
            parameters=(
                Parameter(("step_id",)),
                Parameter(("block_reason",)),
            ),
        ),
        Tool(
            id="count_pending_workflow_steps",
            names=("count_pending_workflow_steps",),
            descriptions=("Count pending steps without checking their dependencies.",),
            parameters=(Parameter(("step_statuses",)),),
        ),
        Tool(
            id="render_step_dependency_diagram",
            names=("render_step_dependency_diagram",),
            descriptions=(
                "Render the declared links between steps without considering status.",
            ),
            parameters=(Parameter(("dependency_links",)),),
        ),
    ),
    tasks=(
        Task(
            id="start",
            traces=(
                (
                    User(
                        (
                            "Start the unique runnable step: {steps}. Entries are ID, status, dependency ID (or none). A step is runnable only if pending and its dependency is completed or none.",
                            "Steps are {steps}, as ID, status, dependency ID or none. Start the only pending step whose dependency is completed or absent.",
                            "Simulate starting the runnable step in {steps}. Entries give ID, status and dependency ID or none; runnable means pending with a completed or absent dependency.",
                            "Among {steps}, start the sole runnable step in the simulation. Each entry is ID, status, dependency ID or none; it must be pending and its dependency completed or absent.",
                            "The steps {steps} are listed as ID, status, dependency ID or none. Simulate starting the pending step with no dependency or a completed one.",
                            "Identify and simulate starting the only runnable step in {steps}: each entry gives ID, status, dependency ID or none, and runnable requires pending status plus a completed or absent dependency.",
                            "Which step can run? In {steps}, entries are ID, status, dependency ID or none. Simulate starting the pending step whose dependency is completed or none.",
                            "Using {steps} (ID, status, dependency ID or none), simulate a start for the step that is pending and has either no dependency or a completed dependency.",
                            "Simulate launching the unique pending step in {steps} whose dependency is completed or none. Records give ID, status and dependency ID or none.",
                            "From the step list {steps}, simulate starting the runnable step: entries specify ID, status and dependency ID or none, and a runnable step is pending with its dependency completed or absent.",
                            "Select and simulate starting the step in {steps} that is pending and whose dependency is none or completed. The entry fields are ID, status, dependency ID or none.",
                            "Given {steps} as ID, status and dependency ID or none, simulate starting the sole step that is pending and has no dependency or a completed dependency.",
                        )
                    ),
                    Call("jobs_start_next_runnable_step"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="dependency_diagram",
            traces=(
                (
                    User(
                        (
                            "Draw the declared links as arrows from prerequisite to dependent. Rows give dependent=prerequisite: {dependency_links}. Do not start steps.",
                            "For {dependency_links} (step=its prerequisite), render arrows pointing from each prerequisite to the step that needs it. Do not consider status.",
                        )
                    ),
                    Call("render_step_dependency_diagram"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_dependency_diagram,
        ),
        Task(
            id="direct_dependents",
            traces=(
                (
                    User(
                        (
                            "Which sample workflow steps directly depend on {step_id}? List them without starting anything.",
                            "Find immediate dependents of {step_id} in the sample dependency graph, excluding steps further downstream.",
                        )
                    ),
                    Call("list_workflow_step_dependents"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_direct_dependents,
        ),
        Task(
            id="block_reason",
            traces=(
                (
                    User(
                        (
                            'Record "{block_reason}" as the reason pending step {step_id} cannot proceed. Leave it pending.',
                            'In the sample workflow, document why {step_id} is blocked: "{block_reason}". Do not launch it.',
                        )
                    ),
                    Call("record_step_block_reason"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_block_reason,
        ),
        Task(
            id="pending_count",
            traces=(
                (
                    User(
                        (
                            "From these workflow statuses, how many steps are pending regardless of dependency? {step_statuses}.",
                            "Tally the steps marked pending in {step_statuses}. Do not check whether they can start.",
                        )
                    ),
                    Call("count_pending_workflow_steps"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_pending_count,
        ),
    ),
)


SIMULATIONS = {
    "jobs_start_next_runnable_step": (prepare, resolve),
    "render_step_dependency_diagram": (direct_case, resolve_dependency_diagram),
    "list_workflow_step_dependents": (direct_case, resolve_direct_dependents),
    "record_step_block_reason": (direct_case, resolve_block_reason),
    "count_pending_workflow_steps": (direct_case, resolve_pending_count),
}
