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


HEALTH = {
    "api": "healthy",
    "worker": "degraded",
    "billing": "healthy",
    "search": "unhealthy",
    "auth": "healthy",
    "gateway": "degraded",
}


def cases(rng, count):
    for _ in range(count):
        yield {"service": rng.choice(tuple(HEALTH))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(service):
    return f"{service}: {HEALTH[service]}"


SERVICE_MONITORING = {  # (dashboard, probe path, upstream dependencies)
    "api": ("dash-api-requests", "/health/live", "auth, catalog"),
    "worker": ("dash-worker-queues", "/healthz", "queue, storage"),
    "billing": ("dash-billing-ledger", "/status/ready", "ledger, rate-card"),
    "search": ("dash-search-index", "/ready", "catalog, index-store"),
    "auth": ("dash-auth-sessions", "/probe/live", "identity-store"),
    "gateway": ("dash-gateway-overview", "/health/ready", "api, auth, search"),
}
AVAILABILITY_MONTHS = ("2026-04", "2026-05", "2026-06")
AVAILABILITY = {
    "api": ("99.91", "99.98", "99.95"),
    "worker": ("99.79", "99.87", "99.92"),
    "billing": ("99.99", "99.98", "100.00"),
    "search": ("99.68", "99.97", "99.84"),
    "auth": ("99.99", "100.00", "99.96"),
    "gateway": ("99.88", "99.91", "99.98"),
}


def monitoring_cases(rng, count):
    for _ in range(count):
        yield {"service_name": rng.choice(tuple(SERVICE_MONITORING))}


def resolve_dashboard(service_name):
    return SERVICE_MONITORING[service_name][0]


def resolve_probe(service_name):
    return SERVICE_MONITORING[service_name][1]


def resolve_dependencies(service_name):
    return SERVICE_MONITORING[service_name][2]


def availability_cases(rng, count):
    for _ in range(count):
        yield {
            "service_name": rng.choice(tuple(AVAILABILITY)),
            "month": rng.choice(AVAILABILITY_MONTHS),
        }


def resolve_availability(service_name, month):
    return AVAILABILITY[service_name][AVAILABILITY_MONTHS.index(month)]


SCHEMA = Schema(
    id="operations_service_health",
    tools=(
        Tool(
            id="operations_service_health",
            names=(
                "get_service_health",
                "lookup_service_health",
                "read_service_health",
                "fetch_sample_service_health",
                "find_service_health_status",
                "retrieve_service_health",
                "get_sample_health_status",
                "lookup_service_status",
                "read_sample_service_status",
                "check_sample_service_health",
            ),
            descriptions=(
                "Look up sample service health.",
                "Get the health of a sample service.",
                "Retrieve the sample health status for a named service.",
                "Look up a service's health in the sample data.",
                "Return the recorded sample health of the specified service.",
                "Read the sample health status associated with a service name.",
                "Find the named service's sample health status.",
                "Fetch the health value for a service from sample data.",
                "Get the sample status of the specified service.",
                "Read the recorded sample health for a service.",
            ),
            parameters=(Parameter(names=("service", "service_name")),),
        ),
        Tool(
            id="read_service_health_probe_path",
            names=("read_service_health_probe_path",),
            descriptions=("Return the configured path of the service's health probe.",),
            parameters=(Parameter(("service_name",)),),
        ),
        Tool(
            id="list_service_dependency_names",
            names=("list_service_dependency_names",),
            descriptions=(
                "List recorded upstream dependencies without querying their health.",
            ),
            parameters=(Parameter(("service_name",)),),
        ),
        Tool(
            id="read_service_availability_history",
            names=("read_service_availability_history",),
            descriptions=(
                "Return the service's monthly availability percentage from historical records.",
            ),
            parameters=(Parameter(("service_name",)), Parameter(("month",))),
        ),
        Tool(
            id="lookup_service_status_dashboard",
            names=("lookup_service_status_dashboard",),
            descriptions=(
                "Retrieve the dashboard reference for a named service, not its status.",
            ),
            parameters=(Parameter(("service_name",)),),
        ),
    ),
    tasks=(
        Task(
            id="health",
            traces=(
                (
                    User(
                        (
                            "What is the health of service {service}?",
                            "Look up the health status for {service}.",
                            "Check the sample health status of {service}.",
                            "How healthy is {service} in the sample data?",
                            "Find the recorded health for service {service}.",
                            "Can you retrieve {service}'s sample health?",
                            "Give me the health value for {service}.",
                            "What status is recorded for the {service} service?",
                            "Please read the sample health for {service}.",
                            "Look up {service} in the service health data.",
                            "I'd like the health status associated with {service}.",
                            "Show the recorded sample health of service {service}.",
                        )
                    ),
                    Call("operations_service_health"),
                    Assistant(("{result}", "Health: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="dashboard",
            traces=(
                (
                    User(
                        (
                            "Which dashboard should I open to monitor sample service {service_name}? Give the reference, not the current status.",
                            "Point me to the monitoring dashboard for {service_name}; do not check whether it is healthy.",
                        )
                    ),
                    Call("lookup_service_status_dashboard"),
                    Assistant(("Dashboard reference: {result}.", "Open {result}.")),
                ),
            ),
            cases=monitoring_cases,
        ),
        Task(
            id="probe",
            traces=(
                (
                    User(
                        (
                            "What URL path is configured for the health probe of sample service {service_name}?",
                            "Which probe path does {service_name} use? I need the path, not the response.",
                        )
                    ),
                    Call("read_service_health_probe_path"),
                    Assistant(("Configured probe path: {result}.",)),
                ),
            ),
            cases=monitoring_cases,
        ),
        Task(
            id="dependencies",
            traces=(
                (
                    User(
                        (
                            "Which upstream services does {service_name} depend on in the sample configuration?",
                            "List the dependencies recorded for {service_name} without checking their health.",
                        )
                    ),
                    Call("list_service_dependency_names"),
                    Assistant(("Upstream dependencies: {result}.",)),
                ),
            ),
            cases=monitoring_cases,
        ),
        Task(
            id="availability",
            traces=(
                (
                    User(
                        (
                            "What monthly availability percentage was recorded for {service_name} in {month}?",
                            "Look up the historical uptime percentage for {service_name} during {month}, not its current health.",
                        )
                    ),
                    Call("read_service_availability_history"),
                    Assistant(("Recorded availability: {result}%.",)),
                ),
            ),
            cases=availability_cases,
        ),
    ),
)


SIMULATIONS = {
    "operations_service_health": (prepare, resolve),
    "lookup_service_status_dashboard": (prepare, resolve_dashboard),
    "read_service_health_probe_path": (prepare, resolve_probe),
    "list_service_dependency_names": (prepare, resolve_dependencies),
    "read_service_availability_history": (prepare, resolve_availability),
}
