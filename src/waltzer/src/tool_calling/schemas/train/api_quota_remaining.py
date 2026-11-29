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
        limit = rng.randint(10, 10000)
        yield {"limit": str(limit), "used": str(rng.randint(0, limit))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(limit, used):
    return str(int(limit) - int(used))


def quota_utilization_cases(rng, count):
    for _ in range(count):
        limit_unit = rng.randint(1, 100)
        yield {
            "limit": str(limit_unit * 100),
            "used": str(limit_unit * rng.randint(0, 100)),
        }


def resolve_quota_utilization(limit, used):
    from fractions import Fraction

    return str(Fraction(100 * int(used), int(limit)))


def burst_rate_cases(rng, count):
    for _ in range(count):
        seconds = rng.randint(2, 45)
        yield {
            "request_count": str(
                seconds * rng.randint(5, 150) + rng.choice((0, seconds // 2))
            ),
            "seconds": str(seconds),
        }


def resolve_burst_rate(request_count, seconds):
    from fractions import Fraction

    return str(Fraction(int(request_count), int(seconds)))


PLAN_LIMITS = {
    ("starter", "minute"): 40,
    ("starter", "day"): 3000,
    ("team", "minute"): 180,
    ("team", "day"): 25000,
    ("studio", "minute"): 600,
    ("studio", "day"): 140000,
}


def plan_limits_cases(rng, count):
    for _ in range(count):
        plan, window = rng.choice(tuple(PLAN_LIMITS))
        yield {"plan": plan, "window": window}


def resolve_plan_limits(plan, window):
    return str(PLAN_LIMITS[plan, window])


QUOTA_RESETS_UTC = {
    "Q-107": "2026-06-19T00:00",
    "Q-208": "2026-06-19T08:30",
    "Q-340": "2026-06-19T12:15",
    "Q-464": "2026-06-20T22:00",
}
RESET_OFFSETS = {"UTC": 0, "UTC-04:00": -4, "UTC+05:00": 5, "UTC+09:00": 9}


def quota_reset_cases(rng, count):
    for _ in range(count):
        yield {
            "quota_id": rng.choice(tuple(QUOTA_RESETS_UTC)),
            "timezone": rng.choice(tuple(RESET_OFFSETS)),
        }


def resolve_quota_reset(quota_id, timezone):
    from datetime import datetime, timedelta

    reset = datetime.fromisoformat(QUOTA_RESETS_UTC[quota_id]) + timedelta(
        hours=RESET_OFFSETS[timezone]
    )
    return f"{reset:%Y-%m-%d %H:%M} {timezone}"


SCHEMA = Schema(
    id="api_quota_remaining",
    tools=(
        Tool(
            id="api_quota_remaining",
            names=(
                "calculate_api_quota_remaining",
                "subtract_api_usage",
                "compute_remaining_api_requests",
                "find_unused_api_quota",
                "calculate_request_headroom",
                "derive_quota_balance",
                "compute_quota_after_usage",
                "find_remaining_request_allowance",
                "subtract_requests_from_limit",
                "determine_api_quota_balance",
            ),
            descriptions=(
                "Subtract requests used from the quota.",
                "Calculate remaining requests.",
                "Compute the request limit minus requests used.",
                "Find unused API quota by subtracting usage from the limit.",
                "Determine how many requests remain within the quota.",
                "Calculate the remaining request allowance after usage.",
                "Subtract the used request count from the API limit.",
                "Return the difference between quota limit and used requests.",
                "Find request headroom from the stated limit and usage.",
                "Compute the unused portion of a request quota.",
            ),
            parameters=(
                Parameter(names=("limit", "quota_limit")),
                Parameter(names=("used", "requests_used")),
            ),
        ),
        Tool(
            id="calculate_request_quota_utilization",
            names=("calculate_request_quota_utilization",),
            descriptions=("Express consumed requests as a percentage of the limit.",),
            parameters=(
                Parameter(("limit",)),
                Parameter(("used",)),
            ),
        ),
        Tool(
            id="lookup_quota_reset_time",
            names=("lookup_quota_reset_time",),
            descriptions=("Show when a sample quota window next rolls over.",),
            parameters=(
                Parameter(("quota_id",)),
                Parameter(("timezone",)),
            ),
        ),
        Tool(
            id="estimate_request_burst_rate",
            names=("estimate_request_burst_rate",),
            descriptions=("Find average requests per second over a short interval.",),
            parameters=(
                Parameter(("request_count",)),
                Parameter(("seconds",)),
            ),
        ),
        Tool(
            id="list_quota_plan_limits",
            names=("list_quota_plan_limits",),
            descriptions=("Show the published request ceilings for a sample plan.",),
            parameters=(
                Parameter(("plan",)),
                Parameter(("window",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="remaining",
            traces=(
                (
                    User(
                        (
                            "An API quota permits {limit} requests and {used} have been used. How many remain?",
                            "The limit is {limit} requests, with {used} used. Subtract usage to find the remaining quota.",
                            "After {used} requests against a {limit}-request API allowance, calculate the unused request count.",
                            "How much request headroom is left if usage stands at {used} and the API cap is {limit} requests?",
                            "Deduct {used} consumed requests from the API quota of {limit}; report the remaining requests.",
                            "The API has already handled {used} requests out of an allowed {limit}. Determine how many more requests fit within the quota.",
                            "Given a request ceiling of {limit} and current usage of {used}, find the remaining API allowance.",
                            "There are {limit} requests in the quota. With {used} spent, what is the balance in requests?",
                            "Calculate limit minus usage for an API with {used} requests used and a limit of {limit} requests.",
                            "Of the {limit} API requests permitted, {used} are consumed. Give the number still available.",
                            "A request budget started at {limit} and usage is now {used} requests. Compute its unused portion.",
                            "If the API request limit is {limit}, what remains after {used} requests have been used?",
                        )
                    ),
                    Call("api_quota_remaining"),
                    Assistant(
                        ("{result} requests remain.", "{result} requests remain.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="quota_utilization",
            traces=(
                (
                    User(
                        (
                            "We have used {used} requests out of a {limit}-request quota. What percentage of the allowance have we consumed?",
                            "Express current usage ({used} requests against a limit of {limit}) as a percentage of the request cap.",
                        )
                    ),
                    Call("calculate_request_quota_utilization"),
                    Assistant(("The quota is {result}% used.",)),
                ),
            ),
            cases=quota_utilization_cases,
        ),
        Task(
            id="burst_rate",
            traces=(
                (
                    User(
                        (
                            "During a burst of {seconds} seconds we counted {request_count} requests. Find the mean rate in requests per second.",
                            "What throughput did the service average when it received {request_count} requests over {seconds} seconds? Give an exact rate.",
                        )
                    ),
                    Call("estimate_request_burst_rate"),
                    Assistant(
                        ("The mean burst rate is {result} requests per second.",)
                    ),
                ),
            ),
            cases=burst_rate_cases,
        ),
        Task(
            id="plan_limits",
            traces=(
                (
                    User(
                        (
                            "How many requests does the sample {plan} plan allow in a {window} window? Ignore usage.",
                            "Give me the published {window} request ceiling for the fictional {plan} tier.",
                        )
                    ),
                    Call("list_quota_plan_limits"),
                    Assistant(("The published ceiling is {result} requests.",)),
                ),
            ),
            cases=plan_limits_cases,
        ),
        Task(
            id="quota_reset",
            traces=(
                (
                    User(
                        (
                            "When does the next quota reset occur in {timezone} for sample quota {quota_id}?",
                            "Read the fictional rollover schedule for {quota_id} and express the next reset in {timezone}.",
                        )
                    ),
                    Call("lookup_quota_reset_time"),
                    Assistant(("The next reset is {result}.",)),
                ),
            ),
            cases=quota_reset_cases,
        ),
    ),
)


SIMULATIONS = {
    "api_quota_remaining": (prepare, resolve),
    "calculate_request_quota_utilization": (prepare, resolve_quota_utilization),
    "estimate_request_burst_rate": (prepare, resolve_burst_rate),
    "list_quota_plan_limits": (prepare, resolve_plan_limits),
    "lookup_quota_reset_time": (prepare, resolve_quota_reset),
}
