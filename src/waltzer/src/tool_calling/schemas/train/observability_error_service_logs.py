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


LOGS = {
    "api": "request timeout",
    "worker": "job failed",
    "billing": "payment rejected",
    "search": "index unavailable",
    "auth": "token expired",
    "gateway": "upstream reset",
}


def cases(rng, count):
    for _ in range(count):
        services = rng.sample(tuple(LOGS), 3)
        errors = rng.sample(("E101", "E102", "E103", "E104", "E105", "E106"), 3)
        rows = list(zip(errors, services))
        yield {
            "error": rng.choice(errors),
            "rows": rows,
            "events": "; ".join(f"{error}: {service}" for error, service in rows),
        }


def prepare(*, task_id, case):
    service = next(service for error, service in case["rows"] if error == case["error"])
    return Decision(fields=case, arguments={"service": service})


def resolve(service):
    return f"{service}: {LOGS[service]}"


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


RETENTION_DAYS = {
    "api": 14,
    "worker": 7,
    "billing": 30,
    "search": 21,
    "auth": 45,
    "gateway": 10,
}
ERROR_SUMMARIES = {
    "E101": "Request timed out",
    "E102": "Input was missing",
    "E103": "Queue was full",
    "E104": "Payment was rejected",
    "E105": "Session expired",
    "E106": "Index was unavailable",
}
LOG_COUNTS = {  # (warning count, error count)
    "api": (12, 4),
    "worker": (5, 13),
    "billing": (2, 1),
    "search": (8, 3),
    "auth": (6, 2),
    "gateway": (9, 0),
}
TRACE_REFERENCES = {
    "E101": "sample-trace-142",
    "E102": "sample-trace-178",
    "E103": "sample-trace-227",
    "E104": "sample-trace-316",
    "E105": "sample-trace-345",
    "E106": "sample-trace-452",
}


def prepare_retention(*, task_id, case):
    service = next(service for error, service in case["rows"] if error == case["error"])
    return Decision(fields=case, arguments={"service_name": service})


def resolve_retention(service_name):
    return str(RETENTION_DAYS[service_name])


def summary_cases(rng, count):
    for _ in range(count):
        yield {"error_code": rng.choice(tuple(ERROR_SUMMARIES))}


def resolve_summary(error_code):
    return ERROR_SUMMARIES[error_code]


def log_count_cases(rng, count):
    for _ in range(count):
        yield {
            "service_name": rng.choice(tuple(LOG_COUNTS)),
            "severity": rng.choice(("warning", "error")),
        }


def resolve_log_count(service_name, severity):
    return str(LOG_COUNTS[service_name][("warning", "error").index(severity)])


def trace_cases(rng, count):
    for _ in range(count):
        yield {"error_id": rng.choice(tuple(TRACE_REFERENCES))}


def resolve_trace(error_id):
    return TRACE_REFERENCES[error_id]


SCHEMA = Schema(
    id="observability_error_service_logs",
    tools=(
        Tool(
            id="observability_error_service_logs",
            names=(
                "get_service_logs",
                "lookup_service_logs",
                "read_sample_service_log",
                "fetch_service_log",
                "retrieve_sample_service_logs",
                "find_service_log",
                "get_sample_log_for_service",
                "lookup_sample_service_log",
                "read_service_log",
                "fetch_sample_log_by_service",
            ),
            descriptions=(
                "Get sample logs for a service.",
                "Look up a service's sample log.",
                "Retrieve the sample log for the specified service.",
                "Read the sample log associated with a service name.",
                "Find the named service's sample log entry.",
                "Fetch the recorded sample log for a service.",
                "Look up the sample log by service name.",
                "Return the sample log associated with the given service.",
                "Get the named service's recorded sample log.",
                "Read a service's log from the sample data.",
            ),
            parameters=(Parameter(names=("service", "service_name")),),
        ),
        Tool(
            id="lookup_error_code_summary",
            names=("lookup_error_code_summary",),
            descriptions=(
                "Return the catalog summary for an error code, not the service log.",
            ),
            parameters=(Parameter(("error_code",)),),
        ),
        Tool(
            id="get_service_log_retention",
            names=("get_service_log_retention",),
            descriptions=("Read how many days of logs are retained for a service.",),
            parameters=(Parameter(("service_name",)),),
        ),
        Tool(
            id="count_service_log_entries",
            names=("count_service_log_entries",),
            descriptions=(
                "Return the number of service log entries of a given severity.",
            ),
            parameters=(Parameter(("service_name",)), Parameter(("severity",))),
        ),
        Tool(
            id="find_error_trace_reference",
            names=("find_error_trace_reference",),
            descriptions=("Return the trace reference attached to an error event.",),
            parameters=(Parameter(("error_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="logs",
            traces=(
                (
                    User(
                        (
                            "Get logs for the service associated with error {error}. Error services: {events}.",
                            "Look up the logs of the service for {error}; mappings: {events}.",
                            "Find the service for error {error} in {events}, then retrieve its logs.",
                            "Please fetch the logs for the service linked to {error}. Here are the error-to-service mappings: {events}.",
                            "Using {events}, identify which service has error {error} and look up its logs.",
                            "Error {error} needs investigation. Get its associated service's logs from these mappings: {events}.",
                            "Which service corresponds to {error} in {events}? Retrieve that service's logs.",
                            "Pull the logs for the service named alongside error {error}: {events}.",
                            "For error {error}, read the logs of its service. The mappings are {events}.",
                            "Find logs for the service mapped to {error}; the error-service pairs are {events}.",
                            "Given the associations {events}, get the service logs for error {error}.",
                            "Could you look up the logs of whichever service is associated with {error}? Mappings: {events}.",
                        )
                    ),
                    Call("observability_error_service_logs"),
                    Assistant(("{result}", "Logs: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="retention",
            traces=(
                (
                    User(
                        (
                            "Error-to-service mapping: {events}. How many days of logs does the service tied to {error} retain? Do not fetch the entries.",
                            "Use {events} to identify the service for {error}, then report its log retention period in days.",
                        )
                    ),
                    Call("get_service_log_retention"),
                    Assistant(
                        ("{result} days.", "Logs are retained for {result} days.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="summary",
            traces=(
                (
                    User(
                        (
                            "What short explanation is listed in the sample catalog for error {error_code}?",
                            "Look up the meaning of code {error_code}, not any service logs.",
                        )
                    ),
                    Call("lookup_error_code_summary"),
                    Assistant(("Catalog summary: {result}.",)),
                ),
            ),
            cases=summary_cases,
        ),
        Task(
            id="log_count",
            traces=(
                (
                    User(
                        (
                            "How many {severity}-level entries are in the sample log for {service_name}?",
                            "Give me the count of {severity} entries logged by {service_name}; do not show the entries.",
                        )
                    ),
                    Call("count_service_log_entries"),
                    Assistant(("{result} entries.",)),
                ),
            ),
            cases=log_count_cases,
        ),
        Task(
            id="trace",
            traces=(
                (
                    User(
                        (
                            "Which sample trace reference is attached to error event {error_id}?",
                            "For event {error_id}, look up its trace reference; do not open the trace.",
                        )
                    ),
                    Call("find_error_trace_reference"),
                    Assistant(("Trace reference: {result}.",)),
                ),
            ),
            cases=trace_cases,
        ),
    ),
)


SIMULATIONS = {
    "observability_error_service_logs": (prepare, resolve),
    "get_service_log_retention": (prepare_retention, resolve_retention),
    "lookup_error_code_summary": (prepare_case, resolve_summary),
    "count_service_log_entries": (prepare_case, resolve_log_count),
    "find_error_trace_reference": (prepare_case, resolve_trace),
}
