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
        ids = rng.sample(range(100, 999), 3)
        latencies = rng.sample(range(5, 100), 3)
        statuses = ["reachable", "reachable", "unreachable"]
        rng.shuffle(statuses)
        entries = list(zip(ids, latencies, statuses))
        rng.shuffle(entries)
        yield {
            "routes": "; ".join(
                f"R-{i}={latency}ms,{status}" for i, latency, status in entries
            )
        }


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["routes"].split(";")]
    candidates = [
        (int(details.split("ms,")[0]), route)
        for route, details in entries
        if details.endswith(",reachable")
    ]
    return Decision(fields=case, arguments={"route": min(candidates)[1]})


def resolve(route):
    return f"Selected route {route}"


LATENCY_BUDGETS = {
    "studio audio": "30",
    "interactive demo": "75",
    "scheduled sync": "400",
    "overnight export": "1200",
}
DISPLAY_GROUPS = {
    "classroom": ("Audio", "Displays"),
    "museum-demo": ("Gallery", "Kiosk", "Lobby"),
    "studio": ("Preview", "Recording"),
    "warehouse-demo": ("Archive",),
}


def reachable_count_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 999), rng.randint(3, 6))
        rows = []
        for route_id in ids:
            latency = rng.randint(5, 99)
            status = rng.choice(("reachable", "unreachable"))
            rows.append(f"R-{route_id}={latency}ms,{status}")
        yield {"routes": "; ".join(rows)}


def resolve_reachable_count(routes):
    return str(
        sum(row.rsplit(",", 1)[1].strip() == "reachable" for row in routes.split(";"))
    )


def latency_budget_cases(rng, count):
    for _ in range(count):
        yield {"route_class": rng.choice(tuple(LATENCY_BUDGETS))}


def resolve_latency_budget(route_class):
    return LATENCY_BUDGETS[route_class]


def fewest_hops_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 999), 3)
        counts = rng.sample(range(1, 15), 3)
        yield {
            "route_hop_counts": "; ".join(
                f"R-{i}={hops}" for i, hops in zip(ids, counts)
            )
        }


def resolve_fewest_hops(route_hop_counts):
    entries = (row.strip().split("=") for row in route_hop_counts.split(";"))
    return min(entries, key=lambda entry: int(entry[1]))[0]


def display_groups_cases(rng, count):
    for _ in range(count):
        yield {"table_name": rng.choice(tuple(DISPLAY_GROUPS))}


def resolve_display_groups(table_name):
    return ", ".join(DISPLAY_GROUPS[table_name])


SCHEMA = Schema(
    id="network_reachable_lowest_latency",
    tools=(
        Tool(
            id="network_reachable_lowest_latency",
            names=(
                "select_network_route",
                "report_network_route",
                "record_route_selection",
                "report_selected_route_id",
                "record_selected_route_id",
                "return_route_selection",
                "report_chosen_route",
                "record_route_identifier",
                "return_selected_route_id",
                "report_route_identifier",
            ),
            descriptions=(
                "Report the selected route ID.",
                "Record a route selection without changing routing.",
                "Return the identifier of the selected route without changing routing.",
                "Report the chosen route by ID without modifying network routes.",
                "Record the supplied route identifier as a selection, not a routing change.",
                "Return the selected route ID without applying it to the network.",
                "Report a route selection by its identifier without changing routing.",
                "Record the chosen route ID without modifying routing configuration.",
                "Return the supplied route identifier as the selection only.",
                "Report the selected route identifier rather than changing routes.",
            ),
            parameters=(Parameter(names=("route", "route_id")),),
        ),
        Tool(
            id="read_route_latency_budget",
            names=("read_route_latency_budget",),
            descriptions=("Look up the permitted delay for a route class.",),
            parameters=(Parameter(("route_class",)),),
        ),
        Tool(
            id="count_reachable_routes",
            names=("count_reachable_routes",),
            descriptions=("Count routes marked reachable without selecting one.",),
            parameters=(Parameter(("routes",)),),
        ),
        Tool(
            id="select_lowest_hop_route",
            names=("select_lowest_hop_route",),
            descriptions=(
                "Select the route with the fewest hops, without checking measured latency.",
            ),
            parameters=(Parameter(("route_hop_counts",)),),
        ),
        Tool(
            id="list_route_display_groups",
            names=("list_route_display_groups",),
            descriptions=("List grouping labels assigned to a routing table.",),
            parameters=(Parameter(("table_name",)),),
        ),
    ),
    tasks=(
        Task(
            id="route",
            traces=(
                (
                    User(
                        (
                            "Select the reachable route with lowest latency. Entries are ID=latency,status: {routes}.",
                            "From {routes} (ID=latency,status), select the lowest-latency reachable route; ignore unreachable routes.",
                            "Which route ID has the smallest latency among reachable entries? Routes are ID=latency,status: {routes}.",
                            "Given {routes}, with each entry formatted ID=latency,status, report the reachable route ID with the lowest latency.",
                            "Pick the fastest reachable route from {routes}; entries use ID=latency,status.",
                            "For the routes {routes} (ID=latency,status), identify the reachable ID with minimum latency.",
                            "Consider only reachable routes in {routes}, formatted ID=latency,status, and select the one with the least latency.",
                            "What is the lowest-latency reachable route ID in {routes}? Each entry is ID=latency,status.",
                            "Choose the route ID with the shortest latency among reachable routes: {routes}. Format: ID=latency,status.",
                            "From the ID=latency,status entries {routes}, return the ID of the fastest reachable route.",
                            "Among these routes, {routes}, choose the reachable route with the lowest latency; entries are ID=latency,status.",
                            "Find the minimum-latency reachable route in {routes} and report its ID. Entries follow ID=latency,status.",
                        )
                    ),
                    Call("network_reachable_lowest_latency"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="reachable_count",
            traces=(
                (
                    User(
                        (
                            "In the sample snapshot {routes}, how many entries are marked reachable? Do not pick a route.",
                            "Read these ID=latency,status entries: {routes}. Count reachable routes regardless of delay, without selecting one.",
                        )
                    ),
                    Call("count_reachable_routes"),
                    Assistant(
                        (
                            "Reachable routes: {result}.",
                            "The snapshot contains {result} reachable routes.",
                        )
                    ),
                ),
            ),
            cases=reachable_count_cases,
        ),
        Task(
            id="latency_budget",
            traces=(
                (
                    User(
                        (
                            "How many milliseconds of delay is the {route_class} class allowed on the sample network?",
                            "What upper latency bound is recorded for the {route_class} route class, not a measured delay?",
                        )
                    ),
                    Call("read_route_latency_budget"),
                    Assistant(
                        (
                            "Allowed delay: {result} ms.",
                            "This class has a latency budget of {result} ms.",
                        )
                    ),
                ),
            ),
            cases=latency_budget_cases,
        ),
        Task(
            id="fewest_hops",
            traces=(
                (
                    User(
                        (
                            "On this fictional network diagram, the routes have these ID=hop-count values: {route_hop_counts}. Which ID uses the fewest hops?",
                            "For the sample list {route_hop_counts}, choose the label with the smallest hop count. Do not change any routing.",
                        )
                    ),
                    Call("select_lowest_hop_route"),
                    Assistant(
                        (
                            "Fewest hops: {result}.",
                            "The diagram route with the fewest hops is {result}.",
                        )
                    ),
                ),
            ),
            cases=fewest_hops_cases,
        ),
        Task(
            id="display_groups",
            traces=(
                (
                    User(
                        (
                            "Which headings are assigned to the {table_name} table in the sample routing dashboard?",
                            "List the display group names for the example table {table_name}, not any individual routes.",
                        )
                    ),
                    Call("list_route_display_groups"),
                    Assistant(
                        ("Display groups: {result}.", "The headings are {result}.")
                    ),
                ),
            ),
            cases=display_groups_cases,
        ),
    ),
)


SIMULATIONS = {
    "network_reachable_lowest_latency": (prepare, resolve),
    "count_reachable_routes": (direct_case, resolve_reachable_count),
    "read_route_latency_budget": (direct_case, resolve_latency_budget),
    "select_lowest_hop_route": (direct_case, resolve_fewest_hops),
    "list_route_display_groups": (direct_case, resolve_display_groups),
}
