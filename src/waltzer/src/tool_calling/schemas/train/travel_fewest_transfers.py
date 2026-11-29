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
        transfers = rng.sample(range(5), 3)
        entries = list(zip(routes, transfers))
        rng.shuffle(entries)
        yield {"routes": "; ".join(f"{route}={number}" for route, number in entries)}


def prepare(*, task_id, case):
    entries = [entry.strip().split("=") for entry in case["routes"].split(";")]
    route = min(entries, key=lambda entry: int(entry[1]))[0]
    return Decision(fields=case, arguments={"route": route})


def resolve(route):
    return f"Selected route: {route}"


TRANSFER_STATIONS = {
    "Amber": ("Harbor", "Central"),
    "Birch": ("Museum",),
    "Cedar": (),
    "Delta": ("Park", "Junction", "North"),
}

# Minutes past each hour for onward services in the sample repeating timetable.
ONWARD_DEPARTURES = {
    "Harbor": (10, 40),
    "Central": (0, 15, 30, 45),
    "Museum": (5, 25, 55),
}


def walk_cases(rng, count):
    for _ in range(count):
        stations = rng.sample(
            ("Harbor", "Central", "Museum", "Park", "Junction", "North"), 3
        )
        durations = rng.sample(range(2, 15), 3)
        yield {
            "station_walk_times": "; ".join(
                f"{station}={minutes}" for station, minutes in zip(stations, durations)
            )
        }


def wait_cases(rng, count):
    for _ in range(count):
        hour = rng.randrange(6, 22)
        minute = rng.randrange(60)
        yield {
            "station": rng.choice(tuple(ONWARD_DEPARTURES)),
            "arrival_time": f"{hour:02d}:{minute:02d}",
        }


def transfer_point_cases(rng, count):
    for _ in range(count):
        yield {"route": rng.choice(tuple(TRANSFER_STATIONS))}


def resolve_sum_route_transfer_counts(routes):
    total = sum(int(entry.split("=", 1)[1]) for entry in routes.split(";"))
    return f"{total} transfers"


def resolve_find_shortest_station_walk(station_walk_times):
    entries = (entry.strip().split("=", 1) for entry in station_walk_times.split(";"))
    return min(entries, key=lambda entry: int(entry[1]))[0]


def resolve_estimate_transfer_wait(station, arrival_time):
    minute = int(arrival_time.split(":")[1])
    wait = min((departure - minute) % 60 for departure in ONWARD_DEPARTURES[station])
    return f"{wait} minutes"


def resolve_list_route_transfer_points(route):
    stations = TRANSFER_STATIONS[route]
    return ", ".join(stations) if stations else "no transfers"


SCHEMA = Schema(
    id="travel_fewest_transfers_select",
    tools=(
        Tool(
            id="travel_fewest_transfers_select",
            names=(
                "report_transfer_route",
                "identify_route_choice",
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
                "Return a selected route without reserving it.",
                "State the chosen route by name.",
                "Present the provided route selection.",
                "Identify a route already selected by name.",
                "Show the supplied route choice.",
                "Return the name of a chosen route.",
                "Report a route selection without booking.",
                "Display the provided selected route name.",
                "Provide the chosen route name.",
            ),
            parameters=(Parameter(names=("route", "route_name")),),
        ),
        Tool(
            id="sum_route_transfer_counts",
            names=("sum_route_transfer_counts",),
            descriptions=(
                "Sum the transfer counts across the supplied routes without choosing one.",
            ),
            parameters=(Parameter(("routes",)),),
        ),
        Tool(
            id="find_shortest_station_walk",
            names=("find_shortest_station_walk",),
            descriptions=(
                "Pick the transfer station with the shortest walk between platforms.",
            ),
            parameters=(Parameter(("station_walk_times",)),),
        ),
        Tool(
            id="estimate_transfer_wait",
            names=("estimate_transfer_wait",),
            descriptions=(
                "Estimate waiting time for a change of service at a named station.",
            ),
            parameters=(Parameter(("station",)), Parameter(("arrival_time",))),
        ),
        Tool(
            id="list_route_transfer_points",
            names=("list_route_transfer_points",),
            descriptions=(
                "List the stations where passengers switch services on a specified route.",
            ),
            parameters=(Parameter(("route",)),),
        ),
    ),
    tasks=(
        Task(
            id="fewest",
            traces=(
                (
                    User(
                        (
                            "Choose the route with the fewest transfers. Entries are route=transfer count: {routes}.",
                            "Select the route requiring the smallest number of transfers from {routes}; entries are route=transfer count.",
                            "Report the route with the lowest transfer count in {routes}, formatted route=count.",
                            "Among {routes} (route=transfer count), which route has the fewest transfers? Select it.",
                            "The entries {routes} map routes to transfer counts. Choose the smallest count’s route.",
                            "Find and report the route requiring the least transfers from {routes}; entries are route=transfer count.",
                            "Using route=transfer count entries {routes}, select the minimum-transfer route.",
                            "Which route should be selected for the fewest transfers? Counts by route: {routes}.",
                            "Compare transfer counts in {routes}, each route=count, and select the lowest.",
                            "Choose the route with the smallest transfer count from the route=count list {routes}.",
                            "From {routes}, a list of route=transfer count pairs, identify the least-transfer route.",
                            "Select the route whose transfer count is minimal in {routes} (route=count).",
                        )
                    ),
                    Call("travel_fewest_transfers_select"),
                    Assistant(("{result}.", "The choice is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sum_route_transfer_counts",
            traces=(
                (
                    User(
                        (
                            "Add all transfer counts in {routes} (route=count), without choosing a route.",
                            "What is the combined number of changes across routes {routes}? Each entry is a route and its transfer count.",
                        )
                    ),
                    Call("sum_route_transfer_counts"),
                    Assistant(
                        ("Across all routes: {result}.", "The total is {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_shortest_station_walk",
            traces=(
                (
                    User(
                        (
                            "Platform walks in station=minutes format: {station_walk_times}. Which station has the shortest walk?",
                            "From {station_walk_times}, select the station with the fewest minutes of walking between platforms.",
                        )
                    ),
                    Call("find_shortest_station_walk"),
                    Assistant(
                        (
                            "The shortest walk is at {result}.",
                            "Choose {result} for the shortest platform walk.",
                        )
                    ),
                ),
            ),
            cases=walk_cases,
        ),
        Task(
            id="estimate_transfer_wait",
            traces=(
                (
                    User(
                        (
                            "I arrive at {station} at {arrival_time}. Using the sample repeating timetable, how long until the next onward departure? Boarding at the arrival minute is allowed.",
                            "In the sample timetable, how many minutes must I wait after arriving at {station} at {arrival_time}? A departure at that minute counts.",
                        )
                    ),
                    Call("estimate_transfer_wait"),
                    Assistant(
                        (
                            "The wait is {result}.",
                            "Until the next onward departure: {result}.",
                        )
                    ),
                ),
            ),
            cases=wait_cases,
        ),
        Task(
            id="list_route_transfer_points",
            traces=(
                (
                    User(
                        (
                            "On sample route {route}, where do riders switch services? List the transfer stops in travel order, or say if none.",
                            "Which stations serve as change points on sample route {route}, in order? If the route is direct, say so.",
                        )
                    ),
                    Call("list_route_transfer_points"),
                    Assistant(
                        (
                            "Transfer points: {result}.",
                            "Sample itinerary changes: {result}.",
                        )
                    ),
                ),
            ),
            cases=transfer_point_cases,
        ),
    ),
)


SIMULATIONS = {
    "travel_fewest_transfers_select": (prepare, resolve),
    "sum_route_transfer_counts": (direct_case, resolve_sum_route_transfer_counts),
    "find_shortest_station_walk": (direct_case, resolve_find_shortest_station_walk),
    "estimate_transfer_wait": (direct_case, resolve_estimate_transfer_wait),
    "list_route_transfer_points": (direct_case, resolve_list_route_transfer_points),
}
