from decimal import Decimal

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
        total = rng.choice((100, 200, 250, 400, 500, 1000))
        failed = rng.randint(1, total)
        yield {"failed": str(failed), "total": str(total)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(failed, total):
    return f"{Decimal(failed) * 100 / Decimal(total):.2f}"


def success_rate_cases(rng, count):
    for case in cases(rng, count):
        yield {"failed_requests": case["failed"], "total_requests": case["total"]}


def resolve_success_rate(failed_requests, total_requests):
    total = Decimal(total_requests)
    return f"{100 * (total - Decimal(failed_requests)) / total:.2f}%"


def resolve_success_count(total_requests, failed_requests):
    return str(int(total_requests) - int(failed_requests))


def errors_per_minute_cases(rng, count):
    for _ in range(count):
        yield {
            "elapsed_minutes": str(rng.randint(1, 90)),
            "failed_requests": str(rng.randint(0, 300)),
        }


def resolve_errors_per_minute(failed_requests, elapsed_minutes):
    return f"{Decimal(failed_requests) / Decimal(elapsed_minutes):.2f}"


def budget_cases(rng, count):
    for _ in range(count):
        allowed = rng.randint(10, 250)
        observed = max(0, allowed + rng.choice((0, rng.randint(-90, 90))))
        yield {
            "observed_rate": f"{Decimal(observed) / 100:.2f}",
            "allowed_rate": f"{Decimal(allowed) / 100:.2f}",
        }


def resolve_budget(observed_rate, allowed_rate):
    return (
        "over budget"
        if Decimal(observed_rate) > Decimal(allowed_rate)
        else "within budget"
    )


SCHEMA = Schema(
    id="observability_error_rate",
    tools=(
        Tool(
            id="observability_error_rate",
            names=(
                "calculate_error_rate",
                "compute_failure_percentage",
                "calculate_request_failure_rate",
                "compute_error_percentage",
                "calculate_failed_request_percentage",
                "derive_request_error_rate",
                "compute_request_failure_rate",
                "get_error_rate_percentage",
                "calculate_failure_percentage",
                "compute_failed_request_percentage",
            ),
            descriptions=(
                "Calculate failed requests as a percentage of total requests.",
                "Compute failure rate to two decimal places.",
                "Divide failed requests by total requests and return a percentage to two decimals.",
                "Calculate the request error percentage rounded to two decimal places.",
                "Compute failed divided by total times 100, to two decimal places.",
                "Return the failure percentage from failed and total request counts.",
                "Derive the error rate percentage from request counts, rounded to two decimals.",
                "Compute the percentage of requests that failed to two decimal places.",
                "Calculate the failure rate as a percentage of total requests.",
                "Find the percentage of failed requests, rounded to two decimal places.",
            ),
            parameters=(
                Parameter(names=("failed", "failed_requests")),
                Parameter(names=("total", "total_requests")),
            ),
        ),
        Tool(
            id="calculate_successful_request_percentage",
            names=("calculate_successful_request_percentage",),
            descriptions=(
                "Calculate the percentage of requests that completed without error.",
            ),
            parameters=(
                Parameter(("failed_requests",)),
                Parameter(("total_requests",)),
            ),
        ),
        Tool(
            id="calculate_errors_per_minute",
            names=("calculate_errors_per_minute",),
            descriptions=("Report errors per minute for a measured time window.",),
            parameters=(
                Parameter(("failed_requests",)),
                Parameter(("elapsed_minutes",)),
            ),
        ),
        Tool(
            id="count_successful_requests",
            names=("count_successful_requests",),
            descriptions=("Return the raw request count after excluding failures.",),
            parameters=(
                Parameter(("total_requests",)),
                Parameter(("failed_requests",)),
            ),
        ),
        Tool(
            id="check_error_budget_burn",
            names=("check_error_budget_burn",),
            descriptions=(
                "Compare an observed error rate with the rate allowed by an error budget.",
            ),
            parameters=(Parameter(("observed_rate",)), Parameter(("allowed_rate",))),
        ),
    ),
    tasks=(
        Task(
            id="rate",
            traces=(
                (
                    User(
                        (
                            "Of {total} requests, {failed} failed. What is the error rate as a percentage, rounded to two decimal places?",
                            "Calculate failed / total × 100 to two decimal places: failed {failed}, total {total}.",
                            "We had {failed} failures out of {total} requests. Give the error percentage to two decimal places.",
                            "What percentage of {total} requests failed if {failed} failed? Round to two decimals.",
                            "Compute the failure rate as a percentage: {failed} failed requests, {total} total, two decimal places.",
                            "For {total} total requests and {failed} failed requests, report the error rate rounded to hundredths of a percent.",
                            "Please calculate {failed} divided by {total} as a percentage, to two decimal places; these are failed and total requests.",
                            "Out of {total} requests, {failed} were errors. What's the percentage failure rate to two decimal places?",
                            "Give me the request error rate, rounded to two decimal places, for {failed} failures in {total} requests.",
                            "The request count is {total} and the failed count is {failed}; calculate their failure percentage to two decimals.",
                            "How many percent of the {total} requests failed when the failure count was {failed}? Use two decimal places.",
                            "Convert the fraction {failed} failed out of {total} requests into a percentage rounded to two decimal places.",
                        )
                    ),
                    Call("observability_error_rate"),
                    Assistant(
                        ("Error rate: {result}%.", "The failure rate is {result}%.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="success_rate",
            traces=(
                (
                    User(
                        (
                            "Of {total_requests} requests, {failed_requests} failed. What percentage completed without error? Use two decimal places.",
                            "Calculate the share of the {total_requests} requests that succeeded if {failed_requests} returned an error. Give a percentage to two decimals.",
                        )
                    ),
                    Call("calculate_successful_request_percentage"),
                    Assistant(
                        (
                            "Successful requests: {result}.",
                            "The success rate was {result}.",
                        )
                    ),
                ),
            ),
            cases=success_rate_cases,
        ),
        Task(
            id="success_count",
            traces=(
                (
                    User(
                        (
                            "The log lists {total_requests} requests and {failed_requests} failures. How many requests succeeded? Give a raw count.",
                            "After excluding {failed_requests} failed calls from {total_requests} total calls, how many are left? Not a percentage.",
                        )
                    ),
                    Call("count_successful_requests"),
                    Assistant(
                        (
                            "Successful request count: {result}.",
                            "The number of requests that succeeded is {result}.",
                        )
                    ),
                ),
            ),
            cases=success_rate_cases,
        ),
        Task(
            id="errors_per_minute",
            traces=(
                (
                    User(
                        (
                            "Across a {elapsed_minutes}-minute interval, {failed_requests} requests failed. What is the mean number of errors per minute, to two decimal places?",
                            "Spread {failed_requests} failures over {elapsed_minutes} minutes. Give the average error count per minute rounded to two decimals.",
                        )
                    ),
                    Call("calculate_errors_per_minute"),
                    Assistant(
                        (
                            "The mean was {result} errors per minute.",
                            "Mean error frequency: {result} errors/minute.",
                        )
                    ),
                ),
            ),
            cases=errors_per_minute_cases,
        ),
        Task(
            id="budget",
            traces=(
                (
                    User(
                        (
                            "The error budget permits a {allowed_rate}% error rate. The observed rate is {observed_rate}%. Is it over budget or within budget?",
                            "Compare the {observed_rate}% observed rate with a {allowed_rate}% allowance. Say whether the allowance was exceeded, with equality still within budget.",
                        )
                    ),
                    Call("check_error_budget_burn"),
                    Assistant(
                        (
                            "The observed rate is {result}.",
                            "Error budget status: {result}.",
                        )
                    ),
                ),
            ),
            cases=budget_cases,
        ),
    ),
)


SIMULATIONS = {
    "observability_error_rate": (prepare, resolve),
    "calculate_successful_request_percentage": (direct_case, resolve_success_rate),
    "count_successful_requests": (direct_case, resolve_success_count),
    "calculate_errors_per_minute": (direct_case, resolve_errors_per_minute),
    "check_error_budget_burn": (direct_case, resolve_budget),
}
