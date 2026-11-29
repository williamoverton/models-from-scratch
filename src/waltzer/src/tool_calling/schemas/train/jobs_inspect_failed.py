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
        ids = rng.sample(range(100, 1000), 3)
        entries = list(zip(ids, ("failed", "running", "completed")))
        rng.shuffle(entries)
        yield {"jobs": "; ".join(f"J-{ident} {status}" for ident, status in entries)}


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["jobs"].split("; ")]
    job = next(ident for ident, status in entries if status == "failed")
    return Decision(fields=case, arguments={"job": job})


def resolve(job):
    return f"Inspected job {job}"


COMPLETED_OUTPUTS = {
    "J-112": ("summary.csv", "counts.json"),
    "J-128": ("preview.png",),
    "J-151": ("pages.pdf", "index.csv", "manifest.json"),
    "J-172": (),
    "J-213": ("catalog.tsv", "changes.txt"),
    "J-241": ("thumbnail.png", "dimensions.json"),
}
ERROR_DESCRIPTIONS = {
    "R-12": "input file missing",
    "R-23": "unexpected column header",
    "R-31": "empty input file",
    "R-46": "unknown report template",
    "R-55": "duplicate row ID",
    "R-68": "invalid date field",
}
SUBMISSIONS = {
    "J-112": ("river", "reports"),
    "J-128": ("clover", "previews"),
    "J-151": ("vale", "documents"),
    "J-172": ("clover", "reports"),
    "J-213": ("oak", "imports"),
    "J-241": ("vale", "previews"),
}


def cases_completed_outputs(rng, count):
    for _ in range(count):
        completed = rng.choice(tuple(COMPLETED_OUTPUTS))
        failed, running = rng.sample(range(300, 400), 2)
        rows = [f"{completed} completed", f"J-{failed} failed", f"J-{running} running"]
        rng.shuffle(rows)
        yield {"jobs": "; ".join(rows)}


def resolve_completed_outputs(job_id):
    return ", ".join(COMPLETED_OUTPUTS[job_id]) or "No output files"


def prepare_completed_outputs(*, task_id, case):
    rows = (row.split() for row in case["jobs"].split("; "))
    job_id = next(job_id for job_id, status in rows if status == "completed")
    return Decision(fields=case, arguments={"job_id": job_id})


def cases_error_count(rng, count):
    for _ in range(count):
        yield {
            "statuses": ", ".join(
                rng.choices(
                    ("running", "failed", "completed", "queued"), k=rng.randint(3, 8)
                )
            )
        }


def resolve_error_count(statuses):
    return str(statuses.split(", ").count("failed"))


def cases_failure_code(rng, count):
    for _ in range(count):
        yield {"error_code": rng.choice(tuple(ERROR_DESCRIPTIONS))}


def resolve_failure_code(error_code):
    return ERROR_DESCRIPTIONS[error_code]


def cases_submission_fields(rng, count):
    for _ in range(count):
        yield {"job_id": rng.choice(tuple(SUBMISSIONS))}


def resolve_submission_fields(job_id):
    submitter, queue = SUBMISSIONS[job_id]
    return f"Submitter: {submitter}; queue: {queue}"


SCHEMA = Schema(
    id="jobs_inspect_failed",
    tools=(
        Tool(
            id="jobs_inspect_failed",
            names=(
                "inspect_job",
                "inspect_failed_job",
                "simulate_job_inspection",
                "inspect_job_by_id",
                "inspect_selected_job",
                "simulate_inspect_job",
                "review_job_in_simulation",
                "simulate_job_review",
                "inspect_identified_job",
                "simulate_inspection_by_id",
            ),
            descriptions=(
                "Simulate inspection of the supplied job ID.",
                "Inspect a job by ID in the simulation.",
                "Simulate inspecting the specified job.",
                "Inspect the selected job by ID in the simulation.",
                "Simulate a review of the supplied job.",
                "Inspect the given job identifier in the simulation.",
                "Simulate inspection of the selected job ID.",
                "Review the job identified by the caller in the simulation.",
                "Simulate inspecting a job using its ID.",
                "Inspect the specified job as a simulation.",
            ),
            parameters=(Parameter(names=("job", "job_id")),),
        ),
        Tool(
            id="count_jobs_with_errors",
            names=("count_jobs_with_errors",),
            descriptions=(
                "Count failed jobs without returning their IDs or inspecting them.",
            ),
            parameters=(Parameter(("statuses",)),),
        ),
        Tool(
            id="lookup_failure_code_description",
            names=("lookup_failure_code_description",),
            descriptions=(
                "Translate a known job error code into its standard description.",
            ),
            parameters=(Parameter(("error_code",)),),
        ),
        Tool(
            id="read_job_submission_fields",
            names=("read_job_submission_fields",),
            descriptions=("Show the submitter and queue used when a job was created.",),
            parameters=(Parameter(("job_id",)),),
        ),
        Tool(
            id="list_completed_run_outputs",
            names=("list_completed_run_outputs",),
            descriptions=("List artifact names from a completed job.",),
            parameters=(Parameter(("job_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="inspect",
            traces=(
                (
                    User(
                        (
                            "Inspect the only failed job: {jobs}. Entries are ID and status.",
                            "From {jobs}, inspect the job whose status is failed; entries are ID and status.",
                            "The jobs are {jobs}, each given as ID and status. Inspect the one marked failed.",
                            "Which job failed? Inspect it from this ID-and-status list: {jobs}.",
                            "Find and inspect the unique failed job among {jobs}; each entry contains its ID and status.",
                            "Inspect the failed entry in {jobs}, where each job is listed by ID and status.",
                            "Given job IDs and statuses {jobs}, inspect the one whose status is failed.",
                            "In the list {jobs} (ID and status), identify the failed job and inspect it.",
                            "Review the one failed job in {jobs}; the entries give job ID and status.",
                            "The following entries specify job ID and status: {jobs}. Inspect the only job in failed status.",
                            "From the ID-and-status entries {jobs}, select the failed job for inspection.",
                            "Inspect whichever job is marked failed in {jobs}; entries consist of ID and status.",
                        )
                    ),
                    Call("jobs_inspect_failed"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="completed_outputs",
            traces=(
                (
                    User(
                        (
                            "List the output filenames from the completed job in this sample run list: {jobs} (job ID and status).",
                            "From {jobs}, give the recorded artifacts for the entry marked completed, not the failed or running jobs.",
                        )
                    ),
                    Call("list_completed_run_outputs"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_completed_outputs,
        ),
        Task(
            id="error_count",
            traces=(
                (
                    User(
                        (
                            "How many jobs are marked failed in this status list? {statuses}. Do not inspect any jobs.",
                            "Tally only the failed entries: {statuses}. I need a count, not the underlying job records.",
                        )
                    ),
                    Call("count_jobs_with_errors"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_error_count,
        ),
        Task(
            id="failure_code",
            traces=(
                (
                    User(
                        (
                            "What does error code {error_code} mean in the sample job error glossary?",
                            "Translate the recorded failure code {error_code} into its standard description.",
                        )
                    ),
                    Call("lookup_failure_code_description"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_failure_code,
        ),
        Task(
            id="submission_fields",
            traces=(
                (
                    User(
                        (
                            "Who submitted sample job {job_id}, and which queue did it go to at submission?",
                            "Read the original submitter and queue for {job_id} from the sample submission log.",
                        )
                    ),
                    Call("read_job_submission_fields"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_submission_fields,
        ),
    ),
)


SIMULATIONS = {
    "jobs_inspect_failed": (prepare, resolve),
    "list_completed_run_outputs": (
        prepare_completed_outputs,
        resolve_completed_outputs,
    ),
    "count_jobs_with_errors": (direct_case, resolve_error_count),
    "lookup_failure_code_description": (direct_case, resolve_failure_code),
    "read_job_submission_fields": (direct_case, resolve_submission_fields),
}
