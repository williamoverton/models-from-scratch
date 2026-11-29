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
        workers = rng.sample(("W101", "W102", "W103", "W104", "W105", "W106"), 3)
        loads = rng.sample(range(0, 100), 3)
        rows = list(zip(workers, loads))
        yield {
            "rows": rows,
            "workers": "; ".join(f"{worker}: {load} jobs" for worker, load in rows),
        }


def prepare(*, task_id, case):
    worker = min(case["rows"], key=lambda row: row[1])[0]
    return Decision(fields=case, arguments={"worker": worker})


def resolve(worker):
    return f"Selected worker: {worker}."


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


CONCURRENCY_LIMITS = {"W101": 4, "W102": 8, "W103": 3, "W104": 6, "W105": 12, "W106": 2}


def queue_cases(rng, count):
    for _ in range(count):
        workers = rng.sample(tuple(CONCURRENCY_LIMITS), rng.randint(3, 5))
        rows = (
            f"{worker}: {rng.choice((0, rng.randint(1, 40)))} jobs"
            for worker in workers
        )
        yield {"worker_job_counts": "; ".join(rows)}


def resolve_mean(worker_job_counts):
    loads = [
        int(row.split(": ")[1].split()[0]) for row in worker_job_counts.split("; ")
    ]
    return f"{sum(loads) / len(loads):g}"


def resolve_idle(worker_job_counts):
    return str(sum(row.endswith(": 0 jobs") for row in worker_job_counts.split("; ")))


def concurrency_cases(rng, count):
    for _ in range(count):
        yield {"worker_id": rng.choice(tuple(CONCURRENCY_LIMITS))}


def resolve_concurrency(worker_id):
    return str(CONCURRENCY_LIMITS[worker_id])


def throughput_cases(rng, count):
    for _ in range(count):
        workers = rng.sample(tuple(CONCURRENCY_LIMITS), rng.randint(3, 5))
        window = rng.choice((10, 15, 30, 60))
        completed = rng.sample(range(window * 3), len(workers))
        rows = (f"{worker}: {jobs}" for worker, jobs in zip(workers, completed))
        yield {"completion_counts": "; ".join(rows), "window_minutes": str(window)}


def resolve_throughput(completion_counts, window_minutes):
    rows = (row.split(": ") for row in completion_counts.split("; "))
    ranked = sorted(rows, key=lambda row: (-int(row[1]), row[0]))
    return f"Last {window_minutes} min: " + "; ".join(
        f"{worker} ({jobs} completed)" for worker, jobs in ranked
    )


SCHEMA = Schema(
    id="operations_least_loaded_worker",
    tools=(
        Tool(
            id="operations_least_loaded_worker",
            names=(
                "select_worker",
                "choose_least_loaded_worker",
                "record_worker_selection",
                "choose_worker_by_id",
                "select_worker_by_id",
                "register_selected_worker",
                "mark_selected_worker",
                "set_worker_selection",
                "submit_worker_selection",
                "identify_selected_worker",
            ),
            descriptions=(
                "Select a worker by ID.",
                "Record the selected worker.",
                "Register the specified worker as selected.",
                "Mark the given worker ID as the selection.",
                "Submit a selection for the specified worker.",
                "Record which worker was chosen by ID.",
                "Set the selected worker to the provided ID.",
                "Identify the chosen worker by its ID.",
                "Register a worker selection using its ID.",
                "Return confirmation of the specified worker selection.",
            ),
            parameters=(Parameter(names=("worker", "worker_id")),),
        ),
        Tool(
            id="calculate_mean_worker_queue_depth",
            names=("calculate_mean_worker_queue_depth",),
            descriptions=(
                "Average the job counts across workers without making a selection.",
            ),
            parameters=(Parameter(("worker_job_counts",)),),
        ),
        Tool(
            id="read_worker_concurrency_limit",
            names=("read_worker_concurrency_limit",),
            descriptions=("Retrieve the maximum number of jobs allowed on a worker.",),
            parameters=(Parameter(("worker_id",)),),
        ),
        Tool(
            id="count_idle_workers",
            names=("count_idle_workers",),
            descriptions=(
                "Count workers with no jobs without identifying an individual worker.",
            ),
            parameters=(Parameter(("worker_job_counts",)),),
        ),
        Tool(
            id="rank_workers_by_recent_throughput",
            names=("rank_workers_by_recent_throughput",),
            descriptions=(
                "Rank workers by completed jobs in a time window, not current queue length.",
            ),
            parameters=(
                Parameter(("completion_counts",)),
                Parameter(("window_minutes",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="worker",
            traces=(
                (
                    User(
                        (
                            "Select the worker with the fewest jobs: {workers}.",
                            "Choose the least loaded worker, where load is job count: {workers}.",
                            "From {workers}, select the worker handling the fewest jobs.",
                            "Which worker has the smallest job count? Select them from: {workers}.",
                            "Record the worker with the lowest number of jobs: {workers}.",
                            "Pick the least busy worker by job count from {workers}.",
                            "Given these job counts, choose the worker with the minimum load: {workers}.",
                            "Identify and select the worker assigned the fewest jobs in {workers}.",
                            "Workers and job counts: {workers}. Register the least loaded worker.",
                            "Please choose the worker with the lowest job count among {workers}.",
                            "Select the worker carrying the smallest number of jobs: {workers}.",
                            "Compare the job counts in {workers} and record the least loaded worker.",
                        )
                    ),
                    Call("operations_least_loaded_worker"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="mean",
            traces=(
                (
                    User(
                        (
                            "Queue depths: {worker_job_counts}. How many queued jobs are there per worker on average? Do not select a worker.",
                            "Find the arithmetic mean of these worker job counts: {worker_job_counts}. Include workers with zero jobs.",
                        )
                    ),
                    Call("calculate_mean_worker_queue_depth"),
                    Assistant(
                        (
                            "The average is {result} jobs per worker.",
                            "{result} jobs per worker on average.",
                        )
                    ),
                ),
            ),
            cases=queue_cases,
        ),
        Task(
            id="concurrency",
            traces=(
                (
                    User(
                        (
                            "What is the configured maximum number of simultaneous jobs for sample worker {worker_id}?",
                            "For {worker_id}, give the limit on jobs running at once, not its current load.",
                        )
                    ),
                    Call("read_worker_concurrency_limit"),
                    Assistant(("The limit is {result} simultaneous jobs.",)),
                ),
            ),
            cases=concurrency_cases,
        ),
        Task(
            id="idle",
            traces=(
                (
                    User(
                        (
                            "Queue depths: {worker_job_counts}. How many workers have no jobs? Give a count only.",
                            "Count the workers with zero jobs in {worker_job_counts}; do not pick a worker.",
                        )
                    ),
                    Call("count_idle_workers"),
                    Assistant(("{result} workers are idle.",)),
                ),
            ),
            cases=queue_cases,
        ),
        Task(
            id="throughput",
            traces=(
                (
                    User(
                        (
                            "The last {window_minutes} minutes produced these completion totals: {completion_counts}. Rank the workers by most jobs completed first.",
                            "Order workers from highest to lowest throughput using their completion counts over {window_minutes} minutes: {completion_counts}.",
                        )
                    ),
                    Call("rank_workers_by_recent_throughput"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=throughput_cases,
        ),
    ),
)


SIMULATIONS = {
    "operations_least_loaded_worker": (prepare, resolve),
    "calculate_mean_worker_queue_depth": (prepare_case, resolve_mean),
    "read_worker_concurrency_limit": (prepare_case, resolve_concurrency),
    "count_idle_workers": (prepare_case, resolve_idle),
    "rank_workers_by_recent_throughput": (prepare_case, resolve_throughput),
}
