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
        services = rng.sample(
            ("api", "worker", "billing", "search", "auth", "gateway"), 3
        )
        chosen = rng.randrange(3)
        rows = [
            (
                service,
                "unhealthy" if i == chosen else rng.choice(("healthy", "degraded")),
                "yes" if i == chosen else rng.choice(("yes", "no")),
            )
            for i, service in enumerate(services)
        ]
        yield {
            "rows": rows,
            "services": "; ".join(
                f"{service}: {health}, restart allowed={allowed}"
                for service, health, allowed in rows
            ),
        }


def prepare(*, task_id, case):
    service = next(
        service
        for service, health, allowed in case["rows"]
        if health == "unhealthy" and allowed == "yes"
    )
    return Decision(fields=case, arguments={"service": service})


def resolve(service):
    return f"Restart requested for service: {service}."


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


RESTART_RECORDS = {  # (permission, draft impact, last restart)
    "api": (
        "allowed",
        "New requests would briefly wait on standby",
        "2026-04-09 02:14 UTC",
    ),
    "worker": (
        "allowed",
        "Queued jobs would wait until the worker is ready",
        "2026-04-12 01:00 UTC",
    ),
    "billing": (
        "not allowed",
        "Invoice exports would pause briefly",
        "2026-05-02 05:25 UTC",
    ),
    "search": (
        "not allowed",
        "Search indexing would pause briefly",
        "2026-05-13 09:40 UTC",
    ),
    "auth": (
        "not allowed",
        "New sign-ins would be briefly unavailable",
        "2026-05-28 23:12 UTC",
    ),
    "gateway": (
        "allowed",
        "Traffic would shift to the standby instance",
        "2026-06-04 08:06 UTC",
    ),
}


def impact_cases(rng, count):
    for _ in range(count):
        service = rng.choice(tuple(RESTART_RECORDS))
        yield {"service_name": service, "permission": RESTART_RECORDS[service][0]}


def prepare_impact(*, task_id, case):
    return Decision(fields=case, arguments={"service_name": case["service_name"]})


def resolve_impact(service_name):
    return RESTART_RECORDS[service_name][1]


def restart_record_cases(rng, count):
    for _ in range(count):
        yield {"service_name": rng.choice(tuple(RESTART_RECORDS))}


def resolve_policy(service_name):
    return RESTART_RECORDS[service_name][0]


def resolve_last_restart(service_name):
    return RESTART_RECORDS[service_name][2]


def unhealthy_cases(rng, count):
    for _ in range(count):
        services = rng.sample(tuple(RESTART_RECORDS), rng.randint(3, 5))
        rows = (
            f"{service}: {rng.choice(('healthy', 'degraded', 'unhealthy'))}"
            for service in services
        )
        yield {"service_statuses": "; ".join(rows)}


def resolve_unhealthy(service_statuses):
    return str(sum(row.endswith(": unhealthy") for row in service_statuses.split("; ")))


SCHEMA = Schema(
    id="operations_restart_service",
    tools=(
        Tool(
            id="operations_restart_service",
            names=(
                "restart_service",
                "request_service_restart",
                "submit_service_restart",
                "record_service_restart_request",
                "request_restart_for_service",
                "create_service_restart_request",
                "register_service_restart",
                "submit_restart_request",
                "initiate_service_restart_request",
                "record_restart_for_service",
            ),
            descriptions=(
                "Request a simulated restart for a service.",
                "Record a service restart request.",
                "Submit a simulated restart request for the specified service.",
                "Register a restart request using the selected service name.",
                "Request a service restart without actually restarting it.",
                "Record the chosen service for a simulated restart.",
                "Create a restart request for the named service.",
                "Submit the specified service as a simulated restart request.",
                "Register a simulated request to restart the selected service.",
                "Record a request to restart the service identified by name.",
            ),
            parameters=(Parameter(names=("service", "service_name")),),
        ),
        Tool(
            id="read_service_restart_policy",
            names=("read_service_restart_policy",),
            descriptions=(
                "Retrieve the recorded restart permission without making a request.",
            ),
            parameters=(Parameter(("service_name",)),),
        ),
        Tool(
            id="preview_restart_impact",
            names=("preview_restart_impact",),
            descriptions=(
                "Return a draft impact summary without submitting a restart request.",
            ),
            parameters=(Parameter(("service_name",)),),
        ),
        Tool(
            id="count_unhealthy_services",
            names=("count_unhealthy_services",),
            descriptions=(
                "Count services marked unhealthy without inspecting restart permission.",
            ),
            parameters=(Parameter(("service_statuses",)),),
        ),
        Tool(
            id="read_service_last_restart",
            names=("read_service_last_restart",),
            descriptions=(
                "Return the most recent simulated restart timestamp for a service.",
            ),
            parameters=(Parameter(("service_name",)),),
        ),
    ),
    tasks=(
        Task(
            id="restart",
            traces=(
                (
                    User(
                        (
                            "Request a restart for the service that is unhealthy and has restart allowed=yes: {services}.",
                            "Restart the service meeting both conditions: unhealthy and restart allowed=yes. Services: {services}.",
                            "Submit a simulated restart request for the unhealthy service with restart allowed=yes: {services}.",
                            "From {services}, request a restart of the service that is unhealthy and allowed to restart.",
                            "Which service is unhealthy with restart allowed=yes? Request its restart: {services}.",
                            "Record a restart request for the service satisfying both unhealthy and restart allowed=yes: {services}.",
                            "Please request a simulated restart for the eligible unhealthy service in this list: {services}. Eligibility means restart allowed=yes.",
                            "Among these services, select the unhealthy one whose restart is allowed and request its restart: {services}.",
                            "Services: {services}. Submit a restart request only for the unhealthy service marked restart allowed=yes.",
                            "Find the service with unhealthy health and restart allowed=yes in {services}, then request its restart.",
                            "For {services}, register a simulated restart of the service that is unhealthy and permitted to restart.",
                            "Request a restart for whichever service in {services} is both unhealthy and marked restart allowed=yes.",
                        )
                    ),
                    Call("operations_restart_service"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="impact",
            traces=(
                (
                    User(
                        (
                            "{service_name} is unhealthy and a restart is {permission}. For the handoff, show its draft restart impact without submitting a request.",
                            "For unhealthy service {service_name} (restart {permission}), what would a restart affect? I only need a preview.",
                        )
                    ),
                    Call("preview_restart_impact"),
                    Assistant(("Draft impact: {result}.", "Preview only: {result}.")),
                ),
            ),
            cases=impact_cases,
        ),
        Task(
            id="policy",
            traces=(
                (
                    User(
                        (
                            "Does the example restart policy allow a restart for {service_name}? Do not submit one.",
                            "Read the recorded permission to restart {service_name}; no action is needed.",
                        )
                    ),
                    Call("read_service_restart_policy"),
                    Assistant(("Restart is {result}.",)),
                ),
            ),
            cases=restart_record_cases,
        ),
        Task(
            id="unhealthy",
            traces=(
                (
                    User(
                        (
                            "From {service_statuses}, count the services explicitly marked unhealthy. Do not include degraded services.",
                            "How many entries in {service_statuses} show an unhealthy status? No restart request is needed.",
                        )
                    ),
                    Call("count_unhealthy_services"),
                    Assistant(("{result} services are unhealthy.",)),
                ),
            ),
            cases=unhealthy_cases,
        ),
        Task(
            id="last_restart",
            traces=(
                (
                    User(
                        (
                            "When did sample service {service_name} last restart?",
                            "Read the latest recorded restart time for {service_name} without making any changes.",
                        )
                    ),
                    Call("read_service_last_restart"),
                    Assistant(("Last restart: {result}.",)),
                ),
            ),
            cases=restart_record_cases,
        ),
    ),
)


SIMULATIONS = {
    "operations_restart_service": (prepare, resolve),
    "preview_restart_impact": (prepare_impact, resolve_impact),
    "read_service_restart_policy": (prepare_case, resolve_policy),
    "count_unhealthy_services": (prepare_case, resolve_unhealthy),
    "read_service_last_restart": (prepare_case, resolve_last_restart),
}
