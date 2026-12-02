"""Keep step-free transfer evidence, suggested routes, and applied changes distinct."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _build_routes():
    rng = Random(8784)
    routes = {}
    for number, receipt in zip(
        rng.sample(range(100, 990), 360), rng.sample(range(1000, 9999), 360)
    ):
        operator = rng.choice(("confirmed", "unknown", "not step-free"))
        station = rng.choice(("confirmed", "unknown", "not step-free"))
        routes[f"R{number}"] = (operator, station, f"C{receipt}")
    return routes


ROUTES = _build_routes()
ROUTE_IDS = tuple(ROUTES)
BOOKINGS = {
    f"B{number}": (route, option)
    for number, (route, option) in enumerate(
        zip(ROUTE_IDS, ROUTE_IDS[120:] + ROUTE_IDS[:120]), start=130
    )
}


def _operator(route):
    state, _, receipt = ROUTES[route]
    result = {"step_free": state}
    if state == "confirmed":
        result["clearance"] = receipt
    return result


def _station(route):
    return {"step_free": ROUTES[route][1]}


def _alternative(booking):
    return {
        "route": BOOKINGS[booking][1],
        "status": "suggested only; step-free not checked",
    }


def _change(booking, route, clearance):
    state, _, receipt = ROUTES[route]
    if (
        booking not in BOOKINGS
        or route == BOOKINGS[booking][0]
        or state != "confirmed"
        or clearance != receipt
    ):
        return {"status": "not changed"}
    return {"status": "changed in sandbox"}


def _compare(operator, station):
    if "unknown" in (operator, station):
        return {"finding": "at least one source lacks evidence"}
    return {"finding": "sources agree" if operator == station else "sources conflict"}


def _cases(state=None):
    eligible = tuple(
        (route, booking)
        for route, data in ROUTES.items()
        if state is None or data[0] == state
        for booking, connections in BOOKINGS.items()
        if route not in connections
    )

    def generate(rng, count):
        for route, booking in rng.sample(eligible, count):
            yield {"route": route, "booking": booking}

    return generate


ROUTE = Parameter(("route", "connection_id"))
BOOKING = Parameter(("booking", "reservation"))
OPERATOR = Call("operator", save_as="feed", route="{route}")
STATION = Call("station", save_as="desk", route="{route}")
ALTERNATIVE = Call("alternative", booking="{booking}")
SWITCH_IF_CLEAR = User(
    (
        "Switch sandbox booking {booking} to {route} only if the operator confirms a step-free transfer. Otherwise show me a suggestion, without changing anything.",
        "For {booking}, make the move to {route} only with operator confirmation of step-free access. No confirmation? Just give me a possible alternative.",
        "I approve moving {booking} onto {route} if its step-free transfer is confirmed by the operator. If not, look up an option but leave my booking alone.",
    )
)

SCHEMA = Schema(
    id="travel_accessibility_connection_uncertainty",
    offer_all_tools=True,
    tools=(
        Tool(
            "operator",
            ("operator_access", "read_carrier_feed"),
            (
                "Check carrier step-free evidence and change clearance.",
                "Read operator confirmation for a transfer.",
            ),
            (ROUTE,),
        ),
        Tool(
            "station",
            ("station_access", "read_station_desk"),
            (
                "Read the station's independent step-free report.",
                "Check step-free access in the station log.",
            ),
            (ROUTE,),
        ),
        Tool(
            "alternative",
            ("suggest_transfer", "list_route_option"),
            (
                "Suggest a route for a booking; does not verify or change it.",
                "Find a possible connection without rebooking.",
            ),
            (BOOKING,),
        ),
        Tool(
            "change",
            ("change_connection", "apply_route_swap"),
            (
                "Change a sandbox booking using operator clearance for the route.",
                "Apply an approved connection swap locally with carrier clearance.",
            ),
            (BOOKING, ROUTE, Parameter(("clearance", "carrier_code"))),
        ),
        Tool(
            "compare",
            ("compare_access_reports", "check_transfer_evidence"),
            (
                "Compare carrier and station step-free observations.",
                "Check whether independent accessibility reports agree.",
            ),
            (
                Parameter(("operator", "carrier_state")),
                Parameter(("station", "desk_state")),
            ),
        ),
    ),
    tasks=(
        Task(
            "authorized_switch",
            (
                (
                    SWITCH_IF_CLEAR,
                    OPERATOR,
                    Call(
                        "change",
                        booking="{booking}",
                        route="{route}",
                        clearance="{feed.clearance}",
                    ),
                    Assistant(
                        (
                            "The operator confirms step-free access. {booking}: {result.status} to {route}.",
                        )
                    ),
                ),
            ),
            _cases("confirmed"),
        ),
        Task(
            "unknown_suggest_only",
            (
                (
                    SWITCH_IF_CLEAR,
                    OPERATOR,
                    ALTERNATIVE,
                    Assistant(
                        (
                            "The operator has no confirmation for {route}. I left {booking} alone. {result.route} is an option, but its access has not been checked.",
                        )
                    ),
                ),
            ),
            _cases("unknown"),
        ),
        Task(
            "inaccessible_suggest_only",
            (
                (
                    SWITCH_IF_CLEAR,
                    OPERATOR,
                    ALTERNATIVE,
                    Assistant(
                        (
                            "{route} is not step-free according to the operator. No change made. Possible alternative: {result.route}, not yet checked for access.",
                        )
                    ),
                ),
            ),
            _cases("not step-free"),
        ),
        Task(
            "carrier_only",
            (
                (
                    User(
                        (
                            "What does the operator know about step-free transfers on {route}?",
                            "Check the carrier's access record for {route}; don't move me.",
                            "For {route}, I need the operator's step-free status, not another route.",
                        )
                    ),
                    OPERATOR,
                    Assistant(
                        (
                            "The operator lists {route} as {feed.step_free} for step-free access.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "station_only",
            (
                (
                    User(
                        (
                            "Can you read the station desk's step-free report for {route}?",
                            "Look up {route} in the station access log, not the carrier feed.",
                            "What has the station recorded about step-free access on {route}?",
                        )
                    ),
                    STATION,
                    Assistant(
                        (
                            "The station's step-free finding for {route} is: {desk.step_free}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "suggest_only",
            (
                (
                    User(
                        (
                            "What else could I take on booking {booking}? Don't switch it.",
                            "Find a backup connection for {booking}, strictly as a suggestion.",
                            "Could I see another possible route for {booking} before deciding anything?",
                        )
                    ),
                    ALTERNATIVE,
                    Assistant(
                        (
                            "{result.route} is a possibility. Its step-free status wasn't checked, and I haven't changed {booking}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "reconcile_sources",
            (
                (
                    User(
                        (
                            "Do the carrier and station agree about step-free access on {route}?",
                            "Cross-check the station's report against the operator for {route}. No changes.",
                            "For {route}, compare both sources; flag a conflict or missing evidence.",
                        )
                    ),
                    OPERATOR,
                    STATION,
                    Call(
                        "compare",
                        operator="{feed.step_free}",
                        station="{desk.step_free}",
                    ),
                    Assistant(
                        (
                            "Operator: {feed.step_free}; station: {desk.step_free}. Result: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "operator": (direct_case, _operator),
    "station": (direct_case, _station),
    "alternative": (direct_case, _alternative),
    "change": (direct_case, _change),
    "compare": (direct_case, _compare),
}
