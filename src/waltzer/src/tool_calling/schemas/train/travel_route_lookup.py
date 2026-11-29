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


ROUTES = {
    ("Harbor", "Museum"): "Blue line",
    ("Museum", "Harbor"): "Blue line",
    ("Airport", "Central"): "Express line",
    ("Central", "Airport"): "Express line",
    ("Central", "Park"): "Green line",
    ("Park", "Central"): "Green line",
    ("Harbor", "Airport"): "Coastal line",
    ("Airport", "Harbor"): "Coastal line",
}


def cases(rng, count):
    for _ in range(count):
        origin, destination = rng.choice(tuple(ROUTES))
        yield {"origin": origin, "destination": destination}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


STATION_ZONES = {
    "Harbor": "B",
    "Museum": "A",
    "Airport": "D",
    "Central": "A",
    "Park": "C",
}
LINE_COLORS = {
    "Blue line": "cobalt blue",
    "Express line": "gold",
    "Green line": "fern green",
    "Coastal line": "coral",
}
LANDMARK_WALKS = {
    "Market Hall": {"Central": 220, "Museum": 410, "Harbor": 590},
    "Hillside Library": {"Park": 180, "Central": 320, "Museum": 710},
    "Ferry Plaza": {"Harbor": 90, "Airport": 940, "Park": 480},
    "Foundry Gallery": {"Museum": 140, "Central": 170, "Park": 650},
}


def landmark_cases(rng, count):
    for _ in range(count):
        yield {"origin": rng.choice(tuple(LANDMARK_WALKS))}


def line_color_cases(rng, count):
    for _ in range(count):
        yield {"line": rng.choice(tuple(LINE_COLORS))}


def station_pair_cases(rng, count):
    for _ in range(count):
        origin, destination = rng.sample(tuple(STATION_ZONES), 2)
        yield {"origin": origin, "destination": destination}


def resolve_get_endpoint_zone_pair(origin, destination):
    return f"{origin}: zone {STATION_ZONES[origin]}; {destination}: zone {STATION_ZONES[destination]}"


def resolve_find_nearest_stop_to_origin(origin):
    distances = LANDMARK_WALKS[origin]
    return min(distances, key=distances.__getitem__)


def resolve_lookup_transit_line_color(line):
    return LINE_COLORS[line]


def resolve_list_transfer_stations_between_stops(origin, destination):
    interchanges = []
    for station in STATION_ZONES:
        first_line = ROUTES.get((origin, station))
        second_line = ROUTES.get((station, destination))
        if first_line and second_line and first_line != second_line:
            interchanges.append(station)
    return ", ".join(sorted(interchanges)) if interchanges else "none"


SCHEMA = Schema(
    id="travel_route_lookup",
    tools=(
        Tool(
            id="travel_route_lookup",
            names=(
                "lookup_route",
                "find_transit_line",
                "lookup_direct_line",
                "get_sample_route",
                "find_sample_line",
                "lookup_station_route",
                "get_direct_route",
                "find_direct_transit_line",
                "retrieve_station_line",
                "lookup_sample_transit_route",
            ),
            descriptions=(
                "Look up a direct line in the sample network by origin and destination.",
                "Find the sample direct route between two stations.",
                "Retrieve the sample line connecting the specified stations.",
                "Return the sample direct line for an origin and destination.",
                "Look up the sample transit route between two stations.",
                "Find the direct line for a sample station pair.",
                "Get the sample route connecting an origin to a destination.",
                "Retrieve a direct transit line from the sample network.",
                "Find the sample line for the supplied station pair.",
                "Look up the direct sample route by departure and arrival station.",
            ),
            parameters=(
                Parameter(names=("origin", "from_station")),
                Parameter(names=("destination", "to_station")),
            ),
        ),
        Tool(
            id="find_nearest_stop_to_origin",
            names=("find_nearest_stop_to_origin",),
            descriptions=(
                "Locate the nearest stop to a supplied origin, without routing to a destination.",
            ),
            parameters=(Parameter(("origin",)),),
        ),
        Tool(
            id="lookup_transit_line_color",
            names=("lookup_transit_line_color",),
            descriptions=("Return the map color for a named transit line.",),
            parameters=(Parameter(("line",)),),
        ),
        Tool(
            id="list_transfer_stations_between_stops",
            names=("list_transfer_stations_between_stops",),
            descriptions=(
                "List interchange stations between two stops rather than identifying a direct line.",
            ),
            parameters=(Parameter(("origin",)), Parameter(("destination",))),
        ),
        Tool(
            id="get_endpoint_zone_pair",
            names=("get_endpoint_zone_pair",),
            descriptions=(
                "Return the fare zones of the two endpoints without identifying a line.",
            ),
            parameters=(Parameter(("origin",)), Parameter(("destination",))),
        ),
    ),
    tasks=(
        Task(
            id="route",
            traces=(
                (
                    User(
                        (
                            "Which direct line goes from {origin} to {destination} in the sample network?",
                            "Find the sample transit route from {origin} to {destination}.",
                            "In the sample network, identify the direct line connecting {origin} to {destination}.",
                            "Look up the sample direct line from {origin} to {destination}.",
                            "For a trip from {origin} to {destination}, which direct line does the sample network list?",
                            "Find the line serving {origin} to {destination} directly in the sample network.",
                            "What sample network line connects {origin} and {destination} directly?",
                            "Give the sample direct transit line for origin {origin} and destination {destination}.",
                            "Consult the sample network: which direct line runs from {origin} to {destination}?",
                            "Identify the sample route between {origin} and {destination}.",
                            "Using the sample transit network, retrieve the direct route from {origin} to {destination}.",
                            "From {origin} to {destination}, name the direct line in the sample network.",
                        )
                    ),
                    Call("travel_route_lookup"),
                    Assistant(("The route is {result}.", "Take the {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_endpoint_zone_pair",
            traces=(
                (
                    User(
                        (
                            "What fare zones are {origin} and {destination} in, respectively, in the sample network?",
                            "Give the sample fare zones for this trip’s endpoints in order: first {origin}, then {destination}.",
                        )
                    ),
                    Call("get_endpoint_zone_pair"),
                    Assistant(
                        (
                            "Endpoint fare zones: {result}.",
                            "In origin-to-destination order: {result}.",
                        )
                    ),
                ),
            ),
            cases=station_pair_cases,
        ),
        Task(
            id="find_nearest_stop_to_origin",
            traces=(
                (
                    User(
                        (
                            "Which sample transit stop is closest on foot to {origin}? I do not need a route.",
                            "From the sample walking-distance directory, name the nearest boarding stop to {origin}.",
                        )
                    ),
                    Call("find_nearest_stop_to_origin"),
                    Assistant(
                        (
                            "The nearest stop is {result}.",
                            "Closest stop by walking distance: {result}.",
                        )
                    ),
                ),
            ),
            cases=landmark_cases,
        ),
        Task(
            id="lookup_transit_line_color",
            traces=(
                (
                    User(
                        (
                            "What color represents the {line} on the sample transit map?",
                            "Look up the map legend color assigned to the {line} in the sample network.",
                        )
                    ),
                    Call("lookup_transit_line_color"),
                    Assistant(
                        ("The map uses {result}.", "Sample map color: {result}.")
                    ),
                ),
            ),
            cases=line_color_cases,
        ),
        Task(
            id="list_transfer_stations_between_stops",
            traces=(
                (
                    User(
                        (
                            "In the sample network, where could I switch lines on a two-leg trip from {origin} to {destination}? Give all qualifying interchanges or say none.",
                            "For {origin} to {destination}, list stops where one direct leg from the origin meets a different direct line to the destination, or report none.",
                        )
                    ),
                    Call("list_transfer_stations_between_stops"),
                    Assistant(
                        (
                            "Possible interchanges: {result}.",
                            "Single-change stations: {result}.",
                        )
                    ),
                ),
            ),
            cases=station_pair_cases,
        ),
    ),
)


def resolve(origin, destination):
    return ROUTES[origin, destination]


SIMULATIONS = {
    "travel_route_lookup": (prepare, resolve),
    "get_endpoint_zone_pair": (prepare, resolve_get_endpoint_zone_pair),
    "find_nearest_stop_to_origin": (prepare, resolve_find_nearest_stop_to_origin),
    "lookup_transit_line_color": (prepare, resolve_lookup_transit_line_color),
    "list_transfer_stations_between_stops": (
        prepare,
        resolve_list_transfer_stations_between_stops,
    ),
}
