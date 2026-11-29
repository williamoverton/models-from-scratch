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
        limit = rng.randint(1, 5)
        entries = [
            (ids[0], "failed", rng.randrange(limit)),
            (ids[1], "failed", rng.randint(limit, limit + 3)),
            (ids[2], "completed", rng.randrange(limit)),
        ]
        rng.shuffle(entries)
        yield {
            "jobs": "; ".join(
                f"J-{ident} {status} {retries}" for ident, status, retries in entries
            ),
            "limit": str(limit),
        }


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["jobs"].split("; ")]
    job = next(
        ident
        for ident, status, retries in entries
        if status == "failed" and int(retries) < int(case["limit"])
    )
    return Decision(fields=case, arguments={"job": job})


def resolve(job):
    return f"Retry requested for job {job}"


PAST_ATTEMPTS = {
    "J-121": ("no rows in input", "completed"),
    "J-145": ("template not found", "invalid header", "completed"),
    "J-177": ("cancelled", "completed"),
    "J-209": ("invalid date", "duplicate row", "duplicate row"),
    "J-461": ("completed",),
}


def cases_exhausted_retries(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 1000), rng.randint(3, 6))
        limit = rng.randint(1, 5)
        rows = [
            f"J-{ident} {rng.choice(('failed', 'failed', 'completed', 'running'))} {rng.randint(0, limit + 2)}"
            for ident in ids
        ]
        yield {"jobs": "; ".join(rows), "retry_limit": str(limit)}


def resolve_exhausted_retries(failed_job_counts, retry_limit):
    rows = (row.split("=") for row in failed_job_counts.split("; ") if row)
    exhausted = [job_id for job_id, used in rows if int(used) >= int(retry_limit)]
    return ", ".join(exhausted) or "No failed jobs exhausted their retries"


def prepare_exhausted_retries(*, task_id, case):
    rows = (row.split() for row in case["jobs"].split("; "))
    failed = "; ".join(
        f"{job_id}={used}" for job_id, status, used in rows if status == "failed"
    )
    return Decision(
        fields=case,
        arguments={"failed_job_counts": failed, "retry_limit": case["retry_limit"]},
    )


def cases_backoff_delay(rng, count):
    for _ in range(count):
        yield {
            "attempt": str(rng.randint(1, 7)),
            "base_seconds": str(rng.randint(1, 20)),
        }


def resolve_backoff_delay(attempt, base_seconds):
    return f"{int(base_seconds) * 2 ** (int(attempt) - 1)} seconds"


def cases_past_attempt(rng, count):
    for _ in range(count):
        job_id = rng.choice(tuple(PAST_ATTEMPTS))
        yield {
            "job_id": job_id,
            "attempt_number": str(rng.randint(1, len(PAST_ATTEMPTS[job_id]))),
        }


def resolve_past_attempt(job_id, attempt_number):
    return PAST_ATTEMPTS[job_id][int(attempt_number) - 1]


def cases_never_retried_count(rng, count):
    for _ in range(count):
        yield {
            "retry_counts": ", ".join(
                str(rng.choice((0, 0, 1, 2, 3, 4))) for _ in range(rng.randint(3, 8))
            )
        }


def resolve_never_retried_count(retry_counts):
    return str(retry_counts.split(", ").count("0"))


SCHEMA = Schema(
    id="jobs_retry_eligible_by_count",
    tools=(
        Tool(
            id="jobs_retry_eligible_by_count",
            names=(
                "retry_job",
                "request_job_retry",
                "simulate_job_retry",
                "retry_job_by_id",
                "submit_simulated_retry",
                "request_retry_by_id",
                "simulate_retry_request",
                "retry_selected_job",
                "request_selected_job_retry",
                "simulate_retry_job",
            ),
            descriptions=(
                "Simulate retrying the supplied job ID.",
                "Request a simulated retry for a job.",
                "Simulate a retry request for the specified job.",
                "Request a retry for the given job ID in the simulation.",
                "Retry the selected job by ID in the simulation.",
                "Submit a simulated retry for the supplied job.",
                "Simulate requesting another attempt for the identified job.",
                "Issue a simulated retry request for the selected job ID.",
                "Request that the specified job be retried in the simulation.",
                "Simulate retrying the job identified by the caller.",
            ),
            parameters=(Parameter(names=("job", "job_id")),),
        ),
        Tool(
            id="calculate_retry_backoff_seconds",
            names=("calculate_retry_backoff_seconds",),
            descriptions=("Calculate the delay after a given retry attempt.",),
            parameters=(
                Parameter(("attempt",)),
                Parameter(("base_seconds",)),
            ),
        ),
        Tool(
            id="list_exhausted_retry_jobs",
            names=("list_exhausted_retry_jobs",),
            descriptions=("List failed jobs at or above their allowed retry count.",),
            parameters=(
                Parameter(("failed_job_counts",)),
                Parameter(("retry_limit",)),
            ),
        ),
        Tool(
            id="read_previous_attempt_outcome",
            names=("read_previous_attempt_outcome",),
            descriptions=(
                "Read the recorded result of a past attempt without retrying.",
            ),
            parameters=(
                Parameter(("job_id",)),
                Parameter(("attempt_number",)),
            ),
        ),
        Tool(
            id="count_never_retried_jobs",
            names=("count_never_retried_jobs",),
            descriptions=(
                "Count jobs with zero recorded retries, regardless of status.",
            ),
            parameters=(Parameter(("retry_counts",)),),
        ),
    ),
    tasks=(
        Task(
            id="retry",
            traces=(
                (
                    User(
                        (
                            "Retry the only eligible job: {jobs}. Entries are ID, status, retries already attempted. Eligible means failed with fewer than {limit} retries.",
                            "Jobs: {jobs} (ID, status, retry count). Simulate retrying the unique failed job with a retry count strictly below {limit}.",
                            "Simulate a retry for the only eligible job in {jobs}. Entries are ID, status, retries already attempted; eligibility requires failed status and fewer than {limit} retries.",
                            "From {jobs}, select the failed job with fewer than {limit} retries already attempted and simulate retrying it. Entries list ID, status and retry count.",
                            "The job list {jobs} contains ID, status and retries attempted. Simulate a retry for the unique failed job below the {limit}-retry threshold.",
                            "Which job in {jobs} is failed and has attempted strictly fewer than {limit} retries? Simulate retrying it; entries are ID, status, retry count.",
                            "Apply the retry rule to {jobs} (ID, status, retries already attempted): a job must be failed and have fewer than {limit} retries. Simulate the eligible retry.",
                            "Simulate retrying the eligible job from {jobs}; each entry gives ID, status, and retries attempted, and only failed jobs with counts below {limit} qualify.",
                            "With retry limit {limit}, find the failed job in {jobs} whose retries attempted are strictly under the limit and simulate a retry. Entries are ID, status, retry count.",
                            "Request a simulated retry for the sole failed job with fewer than {limit} attempted retries in {jobs}, formatted ID, status, retry count.",
                            "Jobs are listed by ID, status and already-attempted retries: {jobs}. Simulate a retry for the one that failed and has a count less than {limit}.",
                            "Using {limit} as the exclusive retry-count limit, simulate retrying the failed eligible job in {jobs}; entries provide ID, status and retries already attempted.",
                        )
                    ),
                    Call("jobs_retry_eligible_by_count"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="exhausted_retries",
            traces=(
                (
                    User(
                        (
                            "For the audit, list failed jobs that used at least {retry_limit} retries. Entries are ID, status, and retries: {jobs}. Do not retry anything.",
                            "Which failed entries in {jobs} have reached or passed the {retry_limit}-retry limit? Each row gives ID, status, and retries already used.",
                        )
                    ),
                    Call("list_exhausted_retry_jobs"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_exhausted_retries,
        ),
        Task(
            id="backoff_delay",
            traces=(
                (
                    User(
                        (
                            "With a base delay of {base_seconds} seconds and a doubling on each retry, what is the delay after retry {attempt}? Use the base delay for retry 1.",
                            "Compute the wait after attempt {attempt} of this sample retry schedule. Wait {base_seconds} seconds after attempt 1, and double it each later attempt.",
                        )
                    ),
                    Call("calculate_retry_backoff_seconds"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_backoff_delay,
        ),
        Task(
            id="past_attempt",
            traces=(
                (
                    User(
                        (
                            "What outcome was recorded for attempt {attempt_number} of sample job {job_id}? Do not run it again.",
                            "Read the result of past attempt number {attempt_number} for {job_id} in the sample log; attempts are numbered from 1.",
                        )
                    ),
                    Call("read_previous_attempt_outcome"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_past_attempt,
        ),
        Task(
            id="never_retried_count",
            traces=(
                (
                    User(
                        (
                            "These are the retry counts for the jobs: {retry_counts}. How many jobs have never been retried?",
                            "Count the zero-retry jobs in {retry_counts}, regardless of status.",
                        )
                    ),
                    Call("count_never_retried_jobs"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_never_retried_count,
        ),
    ),
)


SIMULATIONS = {
    "jobs_retry_eligible_by_count": (prepare, resolve),
    "list_exhausted_retry_jobs": (prepare_exhausted_retries, resolve_exhausted_retries),
    "calculate_retry_backoff_seconds": (direct_case, resolve_backoff_delay),
    "read_previous_attempt_outcome": (direct_case, resolve_past_attempt),
    "count_never_retried_jobs": (direct_case, resolve_never_retried_count),
}
