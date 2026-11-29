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
        routes = rng.sample(("Amber", "Birch", "Cedar", "Delta", "Elm", "Fjord"), 3)
        transfers = [0, rng.randint(1, 3), rng.randint(1, 3)]
        rng.shuffle(transfers)
        entries = list(zip(routes, transfers))
        rng.shuffle(entries)
        yield {"routes": "; ".join(f"{route}={number}" for route, number in entries)}


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["routes"].split(";")]
    route = next(route for route, transfers in entries if int(transfers) == 0)
    return Decision(fields=case, arguments={"route": route})


def resolve(route):
    return f"Selected route: {route}"


SERVICE_DAYS = {
    "Amber": "daily",
    "Birch": "Monday through Friday",
    "Cedar": "Saturday and Sunday",
    "Delta": "Monday, Wednesday, and Friday",
    "Elm": "Tuesday, Thursday, and Saturday",
    "Fjord": "Saturday only",
}


def transfer_count_cases(rng, count):
    for _ in range(count):
        route_names = rng.sample(tuple(SERVICE_DAYS), 4)
        yield {
            "routes": "; ".join(f"{route}={rng.randrange(4)}" for route in route_names)
        }


def service_day_cases(rng, count):
    for _ in range(count):
        yield {"route": rng.choice(tuple(SERVICE_DAYS))}


def interval_cases(rng, count):
    for _ in range(count):
        route_names = rng.sample(tuple(SERVICE_DAYS), 3)
        intervals = rng.sample(range(5, 61, 5), 3)
        yield {
            "route_intervals": "; ".join(
                f"{route}={interval}" for route, interval in zip(route_names, intervals)
            )
        }


def transfer_entries(routes):
    for entry in routes.split(";"):
        route, count = entry.strip().split("=", 1)
        yield route, int(count)


def resolve_find_one_transfer_routes(routes):
    matches = [route for route, count in transfer_entries(routes) if count == 1]
    return ", ".join(matches) if matches else "none"


def resolve_count_direct_services(routes):
    return str(sum(count == 0 for _, count in transfer_entries(routes)))


def resolve_look_up_route_service_days(route):
    return SERVICE_DAYS[route]


def resolve_compare_direct_service_frequencies(route_intervals):
    entries = (entry.strip().split("=", 1) for entry in route_intervals.split(";"))
    ordered = sorted(entries, key=lambda entry: int(entry[1]))
    return ", ".join(f"{route} (every {minutes} min)" for route, minutes in ordered)


SCHEMA = Schema(
    id="travel_unique_direct_route_select",
    tools=(
        Tool(
            id="travel_unique_direct_route_select",
            names=(
                "report_direct_route_choice",
                "identify_selected_route",
                "return_selected_route",
                "state_route_choice",
                "show_selected_route",
                "report_route_choice",
                "name_selected_route",
                "display_route_choice",
                "present_selected_route",
                "provide_selected_route",
            ),
            descriptions=(
                "Report the supplied selected route name.",
                "Return a selected route without booking it.",
                "State the chosen route by name.",
                "Present the provided route selection.",
                "Identify a route already selected by name.",
                "Show the supplied route choice.",
                "Return the name of a chosen route.",
                "Report a route selection without reservation.",
                "Display the provided selected route name.",
                "Provide the chosen route name.",
            ),
            parameters=(Parameter(names=("route", "route_name")),),
        ),
        Tool(
            id="count_direct_services",
            names=("count_direct_services",),
            descriptions=("Count zero-transfer routes without identifying a route.",),
            parameters=(Parameter(("routes",)),),
        ),
        Tool(
            id="find_one_transfer_routes",
            names=("find_one_transfer_routes",),
            descriptions=("List only routes that require exactly one transfer.",),
            parameters=(Parameter(("routes",)),),
        ),
        Tool(
            id="look_up_route_service_days",
            names=("look_up_route_service_days",),
            descriptions=(
                "Find the days of the week on which a specified route operates.",
            ),
            parameters=(Parameter(("route",)),),
        ),
        Tool(
            id="compare_direct_service_frequencies",
            names=("compare_direct_service_frequencies",),
            descriptions=(
                "Compare the service frequency of named routes from their departure intervals.",
            ),
            parameters=(Parameter(("route_intervals",)),),
        ),
    ),
    tasks=(
        Task(
            id="direct",
            traces=(
                (
                    User(
                        (
                            "Select the direct route from {routes}. Entries are route=transfer count; direct means zero transfers.",
                            "Which route in {routes} is direct? Each entry gives its transfer count, and a direct route has no transfers.",
                            "Report the zero-transfer route in {routes}, where entries are route=transfer count.",
                            "From the route=transfer count list {routes}, select the direct route, meaning zero transfers.",
                            "Which name in {routes} has no transfers? Entries pair route with transfer count; select it.",
                            "Choose the direct option from {routes}: each entry is route=transfer count and direct means zero.",
                            "In {routes}, find and report the route whose transfer count is zero; entries are route=count.",
                            "Identify the direct route among {routes}; route=transfer count, and zero transfers defines direct.",
                            "Using {routes} as route=transfer count, select the route with no transfers.",
                            "The routes and transfer counts are {routes}. Report the one that is direct (zero transfers).",
                            "Find the zero in the route=transfer count entries {routes} and select its route.",
                            "Select the route without transfers from {routes}; the entries map route names to transfer counts.",
                        )
                    ),
                    Call("travel_unique_direct_route_select"),
                    Assistant(("{result}.", "The choice is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_one_transfer_routes",
            traces=(
                (
                    User(
                        (
                            "Which routes in {routes} need exactly one transfer? Entries are route=count. Keep the listed order, or say none.",
                            "From {routes}, list only the routes with one change in their original order. Exclude direct services and routes with more changes; report none if needed.",
                        )
                    ),
                    Call("find_one_transfer_routes"),
                    Assistant(
                        (
                            "Routes with exactly one transfer: {result}.",
                            "Single-transfer options: {result}.",
                        )
                    ),
                ),
            ),
            cases=transfer_count_cases,
        ),
        Task(
            id="count_direct_services",
            traces=(
                (
                    User(
                        (
                            "How many routes in {routes} are direct? Entries are route=transfer count and direct means zero; give just the count.",
                            "Count zero-transfer options in {routes} without naming routes.",
                        )
                    ),
                    Call("count_direct_services"),
                    Assistant(
                        (
                            "The direct route count is {result}.",
                            "Number of direct services: {result}.",
                        )
                    ),
                ),
            ),
            cases=transfer_count_cases,
        ),
        Task(
            id="look_up_route_service_days",
            traces=(
                (
                    User(
                        (
                            "On which days of the week does sample route {route} run?",
                            "Check the example timetable for the operating days of route {route}.",
                        )
                    ),
                    Call("look_up_route_service_days"),
                    Assistant(
                        (
                            "Route service runs {result}.",
                            "Sample operating days: {result}.",
                        )
                    ),
                ),
            ),
            cases=service_day_cases,
        ),
        Task(
            id="compare_direct_service_frequencies",
            traces=(
                (
                    User(
                        (
                            "These direct services have departure intervals in minutes: {route_intervals} (route=interval). Rank them from most frequent to least frequent and include the intervals.",
                            "Order {route_intervals} by how often each direct service leaves, most frequent first, showing each route’s interval in minutes.",
                        )
                    ),
                    Call("compare_direct_service_frequencies"),
                    Assistant(
                        (
                            "From most to least frequent: {result}.",
                            "Service frequency ranking: {result}.",
                        )
                    ),
                ),
            ),
            cases=interval_cases,
        ),
    ),
)


SIMULATIONS = {
    "travel_unique_direct_route_select": (prepare, resolve),
    "find_one_transfer_routes": (direct_case, resolve_find_one_transfer_routes),
    "count_direct_services": (direct_case, resolve_count_direct_services),
    "look_up_route_service_days": (direct_case, resolve_look_up_route_service_days),
    "compare_direct_service_frequencies": (
        direct_case,
        resolve_compare_direct_service_frequencies,
    ),
}
