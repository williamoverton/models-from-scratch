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
        endpoints = rng.sample(
            ("/login", "/orders", "/search", "/users", "/cart", "/health"), 3
        )
        latencies = rng.sample(range(20, 1000), 3)
        rows = list(zip(endpoints, latencies))
        yield {
            "rows": rows,
            "readings": "; ".join(
                f"{endpoint}: {latency} ms" for endpoint, latency in rows
            ),
        }


def prepare(*, task_id, case):
    endpoint = max(case["rows"], key=lambda row: row[1])[0]
    return Decision(fields=case, arguments={"endpoint": endpoint})


def resolve(endpoint):
    return f"Flagged endpoint: {endpoint}."


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


REVIEW_FLAGS = {
    "/login": True,
    "/orders": False,
    "/search": True,
    "/users": False,
    "/cart": True,
    "/health": False,
}


def reading_cases(rng, count):
    for case in cases(rng, count):
        yield {"endpoint_readings": case["readings"]}


def parse_readings(readings):
    return {
        path: int(value.removesuffix(" ms"))
        for path, value in (row.split(": ") for row in readings.split("; "))
    }


def resolve_spread(endpoint_readings):
    values = parse_readings(endpoint_readings).values()
    return str(max(values) - min(values))


def flag_cases(rng, count):
    for _ in range(count):
        yield {"endpoint_path": rng.choice(tuple(REVIEW_FLAGS))}


def resolve_flag(endpoint_path):
    return (
        "flagged for review"
        if REVIEW_FLAGS[endpoint_path]
        else "not flagged for review"
    )


def bucket_cases(rng, count):
    for case in reading_cases(rng, count):
        yield {**case, "bucket_width_ms": rng.choice(("50", "100", "200", "250"))}


def resolve_bucket(endpoint_readings, bucket_width_ms):
    width = int(bucket_width_ms)
    buckets = {}
    for path, latency in parse_readings(endpoint_readings).items():
        buckets.setdefault(latency // width * width, []).append(path)
    return "; ".join(
        f"{low}–{low + width - 1} ms: {', '.join(sorted(buckets[low]))}"
        for low in sorted(buckets)
    )


def baseline_cases(rng, count):
    for case in cases(rng, count):
        baselines = "; ".join(
            f"{path}: {max(1, latency + rng.randint(-140, 140))} ms"
            for path, latency in case["rows"]
        )
        yield {"endpoint_readings": case["readings"], "baselines": baselines}


def resolve_baseline(endpoint_readings, baselines):
    baseline = parse_readings(baselines)
    return "; ".join(
        f"{path}: {latency - baseline[path]:+d} ms"
        for path, latency in sorted(parse_readings(endpoint_readings).items())
    )


SCHEMA = Schema(
    id="observability_highest_latency",
    tools=(
        Tool(
            id="observability_highest_latency",
            names=(
                "flag_endpoint_latency",
                "mark_slow_endpoint",
                "flag_endpoint_by_path",
                "mark_endpoint_for_review",
                "record_flagged_endpoint",
                "flag_selected_endpoint",
                "register_endpoint_for_review",
                "mark_latency_endpoint",
                "submit_endpoint_flag",
                "flag_endpoint_for_review",
            ),
            descriptions=(
                "Flag an endpoint by path.",
                "Mark the specified endpoint for review.",
                "Record a flag for the selected endpoint path.",
                "Mark the given endpoint path for latency review.",
                "Register the selected endpoint for review.",
                "Flag the specified endpoint using its path.",
                "Record the endpoint chosen for latency review.",
                "Submit a review flag for the given endpoint.",
                "Mark the identified endpoint for review by path.",
                "Register a latency review flag for the specified endpoint.",
            ),
            parameters=(Parameter(names=("endpoint", "path")),),
        ),
        Tool(
            id="compute_latency_spread",
            names=("compute_latency_spread",),
            descriptions=(
                "Return the difference between the highest and lowest endpoint latency.",
            ),
            parameters=(Parameter(("endpoint_readings",)),),
        ),
        Tool(
            id="read_endpoint_latency_flag",
            names=("read_endpoint_latency_flag",),
            descriptions=("Check for an existing review flag without creating one.",),
            parameters=(Parameter(("endpoint_path",)),),
        ),
        Tool(
            id="list_endpoint_latency_buckets",
            names=("list_endpoint_latency_buckets",),
            descriptions=(
                "Group latency readings into millisecond ranges without selecting a path.",
            ),
            parameters=(
                Parameter(("endpoint_readings",)),
                Parameter(("bucket_width_ms",)),
            ),
        ),
        Tool(
            id="compare_endpoint_latency_baselines",
            names=("compare_endpoint_latency_baselines",),
            descriptions=(
                "Report latency changes relative to baselines rather than absolute rankings.",
            ),
            parameters=(Parameter(("endpoint_readings",)), Parameter(("baselines",))),
        ),
    ),
    tasks=(
        Task(
            id="latency",
            traces=(
                (
                    User(
                        (
                            "Flag the endpoint with the highest latency: {readings}.",
                            "Mark the slowest endpoint by latency: {readings}.",
                            "Among these latency readings, flag the slowest endpoint: {readings}.",
                            "Please mark the endpoint with the largest latency for review: {readings}.",
                            "Which endpoint has the greatest latency in {readings}? Flag it.",
                            "Review these measurements and flag the highest-latency path: {readings}.",
                            "From {readings}, mark the endpoint taking the longest to respond.",
                            "Flag the endpoint whose latency is maximal in this list: {readings}.",
                            "These are the endpoint latencies: {readings}. Mark the slowest one for review.",
                            "Find the largest latency in {readings} and flag its endpoint.",
                            "Can you flag the slowest path based on these latency measurements? {readings}.",
                            "Use these readings to identify and mark the highest-latency endpoint: {readings}.",
                        )
                    ),
                    Call("observability_highest_latency"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="spread",
            traces=(
                (
                    User(
                        (
                            "Readings: {endpoint_readings}. What gap separates the fastest and slowest measurements? Do not flag a path.",
                            "By how many milliseconds does the largest latency exceed the smallest in {endpoint_readings}?",
                        )
                    ),
                    Call("compute_latency_spread"),
                    Assistant(
                        (
                            "The spread is {result} ms.",
                            "{result} ms separates the extremes.",
                        )
                    ),
                ),
            ),
            cases=reading_cases,
        ),
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Is {endpoint_path} already flagged for latency review in the sample records? Do not change it.",
                            "Read the existing latency-review marker for {endpoint_path}; leave it as it is.",
                        )
                    ),
                    Call("read_endpoint_latency_flag"),
                    Assistant(("The endpoint is {result}.",)),
                ),
            ),
            cases=flag_cases,
        ),
        Task(
            id="bucket",
            traces=(
                (
                    User(
                        (
                            "Group these readings into {bucket_width_ms} ms ranges starting at zero: {endpoint_readings}. Show occupied ranges only.",
                            "Put {endpoint_readings} in nonempty bins of width {bucket_width_ms} ms. The first bin starts at zero.",
                        )
                    ),
                    Call("list_endpoint_latency_buckets"),
                    Assistant(("Latency bins: {result}.",)),
                ),
            ),
            cases=bucket_cases,
        ),
        Task(
            id="baseline",
            traces=(
                (
                    User(
                        (
                            "Current: {endpoint_readings}. Reference: {baselines}. Report current minus reference for each path.",
                            "For each path show the change in milliseconds from {baselines} to {endpoint_readings}.",
                        )
                    ),
                    Call("compare_endpoint_latency_baselines"),
                    Assistant(("Changes by path: {result}.",)),
                ),
            ),
            cases=baseline_cases,
        ),
    ),
)


SIMULATIONS = {
    "observability_highest_latency": (prepare, resolve),
    "compute_latency_spread": (prepare_case, resolve_spread),
    "read_endpoint_latency_flag": (prepare_case, resolve_flag),
    "list_endpoint_latency_buckets": (prepare_case, resolve_bucket),
    "compare_endpoint_latency_baselines": (prepare_case, resolve_baseline),
}
