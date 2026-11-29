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
        durations = rng.sample(range(1, 600), 3)
        entries = list(zip(ids, durations))
        rng.shuffle(entries)
        yield {"jobs": "; ".join(f"J-{ident} {minutes}" for ident, minutes in entries)}


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["jobs"].split("; ")]
    job, _ = max(entries, key=lambda entry: int(entry[1]))
    return Decision(fields=case, arguments={"job": job})


def resolve(job):
    return f"Flagged job {job}"


HEARTBEAT_MINUTES = {
    "J-114": 0,
    "J-132": 1,
    "J-147": 4,
    "J-162": 6,
    "J-175": 11,
    "J-198": 15,
}


def cases_total_elapsed(rng, count):
    for _ in range(count):
        yield {
            "elapsed_minutes": ", ".join(
                str(rng.randint(1, 150)) for _ in range(rng.randint(2, 6))
            )
        }


def resolve_total_elapsed(elapsed_minutes):
    return f"{sum(map(int, elapsed_minutes.split(', ')))} minutes"


def cases_near_runtime_limit(rng, count):
    for _ in range(count):
        limit = rng.randint(15, 180)
        yield {
            "job_id": f"J-{rng.randrange(100, 1000)}",
            "elapsed_minutes": str(limit - rng.choice((0, 1, 4, 5, 6, 10))),
            "limit_minutes": str(limit),
        }


def resolve_near_runtime_limit(job_id, elapsed_minutes, limit_minutes):
    remaining = int(limit_minutes) - int(elapsed_minutes)
    return f"Flagged {job_id}" if 0 <= remaining <= 5 else f"No flag for {job_id}"


def cases_longest_queue_wait(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 1000), 4)
        times = rng.sample(range(121), 4)
        yield {
            "queue_wait_times": "; ".join(
                f"J-{ident}={time}" for ident, time in zip(ids, times)
            )
        }


def resolve_longest_queue_wait(queue_wait_times):
    rows = (row.split("=") for row in queue_wait_times.split("; "))
    job_id, _ = max(rows, key=lambda row: int(row[1]))
    return f"Flagged {job_id} for queue wait"


def cases_heartbeat_age(rng, count):
    for _ in range(count):
        yield {"job_id": rng.choice(tuple(HEARTBEAT_MINUTES))}


def resolve_heartbeat_age(job_id):
    return f"{HEARTBEAT_MINUTES[job_id]} min"


SCHEMA = Schema(
    id="jobs_flag_longest_running",
    tools=(
        Tool(
            id="jobs_flag_longest_running",
            names=(
                "flag_job",
                "mark_job",
                "simulate_job_flag",
                "flag_job_by_id",
                "mark_selected_job",
                "simulate_mark_job",
                "flag_selected_job",
                "mark_job_by_id",
                "simulate_flag_job",
                "tag_job_in_simulation",
            ),
            descriptions=(
                "Simulate flagging the supplied job ID.",
                "Mark a job by ID in the simulation.",
                "Simulate marking the specified job.",
                "Flag the selected job by ID in the simulation.",
                "Simulate applying a flag to the supplied job.",
                "Mark the given job identifier in the simulation.",
                "Simulate a flag for the selected job ID.",
                "Flag the job identified by the caller in the simulation.",
                "Simulate marking a job for attention by ID.",
                "Apply a simulated flag to the specified job.",
            ),
            parameters=(Parameter(names=("job", "job_id")),),
        ),
        Tool(
            id="flag_job_near_runtime_limit",
            names=("flag_job_near_runtime_limit",),
            descriptions=("Mark a job approaching its own configured time limit.",),
            parameters=(
                Parameter(("job_id",)),
                Parameter(("elapsed_minutes",)),
                Parameter(("limit_minutes",)),
            ),
        ),
        Tool(
            id="total_running_job_minutes",
            names=("total_running_job_minutes",),
            descriptions=("Add elapsed minutes across currently running jobs.",),
            parameters=(Parameter(("elapsed_minutes",)),),
        ),
        Tool(
            id="flag_longest_queue_wait",
            names=("flag_longest_queue_wait",),
            descriptions=("Flag the job that waited longest before starting.",),
            parameters=(Parameter(("queue_wait_times",)),),
        ),
        Tool(
            id="read_job_heartbeat_age",
            names=("read_job_heartbeat_age",),
            descriptions=(
                "Find the number of minutes since a running job's last heartbeat.",
            ),
            parameters=(Parameter(("job_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Flag the longest-running job: {jobs}. All are running; entries are ID and elapsed minutes.",
                            "The running jobs are {jobs}, listed as ID and elapsed minutes. Flag the job with the largest elapsed duration.",
                            "All these jobs are running: {jobs}. Entries give ID and elapsed minutes; flag the one running longest.",
                            "From {jobs}, flag the running job with the most elapsed minutes. Each entry is ID and elapsed minutes; all are running.",
                            "Compare elapsed minutes for the running jobs {jobs} (ID and elapsed minutes) and flag the longest-running one.",
                            "The entries {jobs} list ID and elapsed minutes for running jobs. Flag the job with the greatest duration.",
                            "Which of the running jobs {jobs} has run longest? Flag it; entries contain ID and elapsed minutes.",
                            "Flag the maximum-duration job in {jobs}. All jobs are running, and each entry gives ID and elapsed minutes.",
                            "Given running jobs {jobs}, expressed as ID and elapsed minutes, flag the job with the highest elapsed time.",
                            "Each entry in {jobs} is a running job ID and its elapsed minutes. Flag the one with the most minutes.",
                            "Find the longest elapsed duration among the running jobs {jobs} and flag its job; entries are ID and elapsed minutes.",
                            "The running-job list {jobs} contains ID and elapsed minutes. Flag the job that has been running the longest.",
                        )
                    ),
                    Call("jobs_flag_longest_running"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="total_elapsed",
            traces=(
                (
                    User(
                        (
                            "These running jobs have elapsed times of {elapsed_minutes} minutes. What is their combined runtime?",
                            "Add the elapsed minutes for all running jobs: {elapsed_minutes}. Do not flag a job.",
                        )
                    ),
                    Call("total_running_job_minutes"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_total_elapsed,
        ),
        Task(
            id="near_runtime_limit",
            traces=(
                (
                    User(
                        (
                            "Job {job_id} has run for {elapsed_minutes} minutes out of a {limit_minutes}-minute limit. Simulate flagging it only if 0 to 5 minutes remain.",
                            "Apply the sample runtime warning to {job_id} if it is at most five minutes below the limit, including equality. Elapsed: {elapsed_minutes}; limit: {limit_minutes}, both in minutes.",
                        )
                    ),
                    Call("flag_job_near_runtime_limit"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_near_runtime_limit,
        ),
        Task(
            id="longest_queue_wait",
            traces=(
                (
                    User(
                        (
                            "Flag the job that waited longest before starting. Entries are job ID=minutes in queue: {queue_wait_times}.",
                            "Here are pre-start queue delays: {queue_wait_times} (job ID=minutes). Flag the longest wait, not the longest runtime.",
                        )
                    ),
                    Call("flag_longest_queue_wait"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_longest_queue_wait,
        ),
        Task(
            id="heartbeat_age",
            traces=(
                (
                    User(
                        (
                            "How many minutes have passed since the last heartbeat from running job {job_id} in the sample monitor?",
                            "Look up the age in minutes of {job_id}’s most recent heartbeat, not its runtime.",
                        )
                    ),
                    Call("read_job_heartbeat_age"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_heartbeat_age,
        ),
    ),
)


SIMULATIONS = {
    "jobs_flag_longest_running": (prepare, resolve),
    "total_running_job_minutes": (direct_case, resolve_total_elapsed),
    "flag_job_near_runtime_limit": (direct_case, resolve_near_runtime_limit),
    "flag_longest_queue_wait": (direct_case, resolve_longest_queue_wait),
    "read_job_heartbeat_age": (direct_case, resolve_heartbeat_age),
}
