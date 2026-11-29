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
        ids = rng.sample(range(100, 1000), 3)
        codes = [
            rng.choice((429, 500, 502, 503, 504)),
            *rng.sample((200, 201, 400, 401, 403, 404), 2),
        ]
        entries = list(zip(ids, codes))
        rng.shuffle(entries)
        yield {"responses": "; ".join(f"R-{ident} {code}" for ident, code in entries)}


def prepare(*, task_id, case):
    entries = [entry.split() for entry in case["responses"].split("; ")]
    response = next(
        ident for ident, code in entries if int(code) == 429 or 500 <= int(code) <= 599
    )
    return Decision(fields=case, arguments={"response": response})


def resolve(response):
    return f"Retry requested for response {response}"


ATTEMPT_HISTORY = {
    "R-113": (503,),
    "R-247": (429, 429, 200),
    "R-314": (502, 503),
    "R-526": (500, 504, 502),
    "R-611": (404,),
    "R-879": (503, 201),
}


def attempt_history_cases(rng, count):
    for _ in range(count):
        response_id = rng.choice(tuple(ATTEMPT_HISTORY))
        yield {
            "response_id": response_id,
            "status_code": str(ATTEMPT_HISTORY[response_id][-1]),
        }


def prepare_attempt_history(*, task_id, case):
    return Decision(fields=case, arguments={"response_id": case["response_id"]})


def resolve_attempt_history(response_id):
    return "; ".join(
        f"attempt {number}: HTTP {code}"
        for number, code in enumerate(ATTEMPT_HISTORY[response_id], 1)
    )


def retry_backoff_cases(rng, count):
    for _ in range(count):
        yield {
            "attempt_number": str(rng.randint(1, 7)),
            "base_delay": str(rng.randint(1, 25)),
        }


def prepare_response_lookup(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve_retry_backoff(attempt_number, base_delay):
    return str(int(base_delay) * 2 ** (int(attempt_number) - 1))


HTTP_CLASSES = {
    1: "informational response",
    2: "successful response",
    3: "redirection",
    4: "client error",
    5: "server error",
}


def http_status_class_cases(rng, count):
    for _ in range(count):
        yield {
            "status_code": str(
                rng.choice(
                    (
                        100,
                        103,
                        200,
                        201,
                        204,
                        301,
                        304,
                        307,
                        400,
                        404,
                        429,
                        500,
                        502,
                        503,
                    )
                )
            )
        }


def resolve_http_status_class(status_code):
    return HTTP_CLASSES[int(status_code) // 100]


POLICY_EXCEPTIONS = {
    ("orders", "2026.1"): "order creation is excluded",
    ("orders", "2026.2"): "order creation and cancellation are excluded",
    ("catalog", "2026.1"): "supplier imports are excluded",
    ("catalog", "2026.2"): "none",
    ("invoices", "2026.2"): "invoice submission is excluded",
}


def policy_exceptions_cases(rng, count):
    for _ in range(count):
        resource, policy_version = rng.choice(tuple(POLICY_EXCEPTIONS))
        yield {"resource": resource, "policy_version": policy_version}


def resolve_policy_exceptions(resource, policy_version):
    return POLICY_EXCEPTIONS[resource, policy_version]


SCHEMA = Schema(
    id="api_retry_eligible_response",
    tools=(
        Tool(
            id="api_retry_eligible_response",
            names=(
                "retry_api_response",
                "request_response_retry",
                "simulate_response_retry",
                "retry_response_by_id",
                "submit_api_retry_request",
                "request_retry_by_response",
                "retry_selected_response",
                "simulate_api_response_retry",
                "send_response_retry_request",
                "request_selected_response_retry",
            ),
            descriptions=(
                "Simulate a retry for the supplied response ID.",
                "Request a simulated response retry by ID.",
                "Submit a simulated retry for the specified API response.",
                "Return a retry request confirmation for the given response ID.",
                "Simulate requesting another attempt for one response.",
                "Request a retry of the selected response in the simulation.",
                "Record a simulated retry request for an API response identifier.",
                "Use a response ID to request a simulated retry.",
                "Simulate sending a retry request for the supplied response.",
                "Request retry of one identified response without performing a real API call.",
            ),
            parameters=(Parameter(names=("response", "response_id")),),
        ),
        Tool(
            id="preview_retry_backoff",
            names=("preview_retry_backoff",),
            descriptions=(
                "Show a proposed wait time without scheduling another attempt.",
            ),
            parameters=(
                Parameter(("attempt_number",)),
                Parameter(("base_delay",)),
            ),
        ),
        Tool(
            id="explain_http_status_class",
            names=("explain_http_status_class",),
            descriptions=("Explain what the class of a response status code means.",),
            parameters=(Parameter(("status_code",)),),
        ),
        Tool(
            id="read_response_attempt_history",
            names=("read_response_attempt_history",),
            descriptions=("List completed attempts for a sample response ID.",),
            parameters=(Parameter(("response_id",)),),
        ),
        Tool(
            id="list_retry_policy_exceptions",
            names=("list_retry_policy_exceptions",),
            descriptions=(
                "Show resource-specific exceptions recorded in the sample policy catalog.",
            ),
            parameters=(
                Parameter(("resource",)),
                Parameter(("policy_version",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="retry",
            traces=(
                (
                    User(
                        (
                            "Retry the only eligible response: {responses}. Entries are ID and status code; eligible codes are 429 and 500–599 inclusive.",
                            "Responses are {responses} (ID, status code). Simulate retrying the unique response with code 429 or 500 through 599, inclusive.",
                            "Request a simulated retry for whichever ID has status 429 or 500–599 inclusive in these ID/status pairs: {responses}.",
                            "Among {responses}, each entry pairs an ID with a status code. Retry the sole entry whose code is 429 or lies from 500 to 599 inclusive.",
                            "The retry policy permits status 429 and every status from 500 through 599, including both endpoints. Apply it to the ID and status entries {responses} and simulate retrying the match.",
                            "Given ID/status-code pairs {responses}, send a simulated retry request for the only response with code 429 or 500–599 inclusive.",
                            "One response qualifies for another attempt: its status is 429 or between 500 and 599 inclusive. Simulate that retry using these ID/code entries: {responses}.",
                            "Inspect the response IDs and status codes in {responses}; only 429 or 500 through 599 inclusive qualifies. Request a simulated retry for the qualifying ID.",
                            "For {responses}, entries consist of response ID and status code. Simulate a retry of the unique response permitted by the 429 or inclusive 500–599 rule.",
                            "Use the status codes in {responses} to pick the sole retryable ID, then simulate its retry. Eligible statuses are 429 and 500–599 inclusive.",
                            "Apply the retry rule to these response ID/status pairs: {responses}. A code of 429 or any code from 500 to 599 inclusive qualifies; simulate retrying that response.",
                            "Which response in {responses} should be retried? Each entry contains an ID and status code, and eligibility is limited to 429 or 500–599 inclusive. Simulate the retry.",
                        )
                    ),
                    Call("api_retry_eligible_response"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="attempt_history",
            traces=(
                (
                    User(
                        (
                            "Sample response {response_id} returned {status_code}. List its completed attempts in order without retrying it.",
                            "Without sending another request, show the recorded sequence of completed attempts for {response_id}, whose latest response was {status_code}.",
                        )
                    ),
                    Call("read_response_attempt_history"),
                    Assistant(("Completed attempts: {result}.",)),
                ),
            ),
            cases=attempt_history_cases,
        ),
        Task(
            id="retry_backoff",
            traces=(
                (
                    User(
                        (
                            "Preview the wait before retry number {attempt_number} using {base_delay} seconds for retry 1 and doubling for each retry. Do not schedule it.",
                            "With a base wait of {base_delay} seconds and a doubling schedule, how long would the pause before retry {attempt_number} be? The first retry uses the base wait.",
                        )
                    ),
                    Call("preview_retry_backoff"),
                    Assistant(("The previewed wait is {result} seconds.",)),
                ),
            ),
            cases=retry_backoff_cases,
        ),
        Task(
            id="http_status_class",
            traces=(
                (
                    User(
                        (
                            "What general outcome does the HTTP status class containing {status_code} represent?",
                            "For HTTP {status_code}, describe what its first-digit class means, not the specific code.",
                        )
                    ),
                    Call("explain_http_status_class"),
                    Assistant(("HTTP status class: {result}.",)),
                ),
            ),
            cases=http_status_class_cases,
        ),
        Task(
            id="policy_exceptions",
            traces=(
                (
                    User(
                        (
                            "What retry-policy exceptions does fictional policy {policy_version} list for {resource}? Do not trigger a retry.",
                            "Read the exception notes for {resource} under sample retry policy {policy_version}; I only need the documented exceptions.",
                        )
                    ),
                    Call("list_retry_policy_exceptions"),
                    Assistant(("Documented exceptions: {result}.",)),
                ),
            ),
            cases=policy_exceptions_cases,
        ),
    ),
)


SIMULATIONS = {
    "api_retry_eligible_response": (prepare, resolve),
    "read_response_attempt_history": (prepare_attempt_history, resolve_attempt_history),
    "preview_retry_backoff": (prepare_response_lookup, resolve_retry_backoff),
    "explain_http_status_class": (prepare_response_lookup, resolve_http_status_class),
    "list_retry_policy_exceptions": (
        prepare_response_lookup,
        resolve_policy_exceptions,
    ),
}
