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


FEATURES = (
    "step-free access",
    "hearing loop",
    "adjustable table",
    "accessible restroom",
)


def cases(rng, count):
    for _ in range(count):
        required = rng.sample(FEATURES, 2)
        names = rng.sample(("Ash", "Birch", "Cedar", "Elm", "Fir", "Hazel"), 3)
        other_features = [feature for feature in FEATURES if feature not in required]
        winner = required + rng.sample(
            other_features, rng.randrange(len(other_features) + 1)
        )
        rooms = [(names[0], winner)]
        for name in names[1:]:
            missing = rng.choice(required)
            available = [feature for feature in FEATURES if feature != missing]
            rooms.append((name, rng.sample(available, rng.randint(1, len(available)))))
        rng.shuffle(rooms)
        yield {
            "requirements": ", ".join(required),
            "rooms": "; ".join(
                f"{name}: {' | '.join(features)}" for name, features in rooms
            ),
        }


def prepare(*, task_id, case):
    required = {feature.strip() for feature in case["requirements"].split(",")}
    matches = []
    for room in case["rooms"].split(";"):
        name, features = room.strip().split(":", 1)
        if required <= {feature.strip() for feature in features.split("|")}:
            matches.append(name)
    return Decision(fields=case, arguments={"room": matches[0]})


_ACCESS_ROUTES = {
    ("Ash", "east lobby"): "Follow the level corridor to the second door on the left.",
    ("Ash", "garden lobby"): "Take the ramp to the level corridor, then turn right.",
    ("Birch", "east lobby"): "Use the lift to level 1 and turn left at the landing.",
    (
        "Cedar",
        "garden lobby",
    ): "Continue through the automatic doors and follow the blue signs.",
}

_HEARING_LOOPS = {
    "Ash": "perimeter loop",
    "Birch": "portable tabletop loop",
    "Cedar": "no hearing loop",
    "Elm": "phased-array loop",
}


def _access_feature_cases(rng, count):
    for _ in range(count):
        items = rng.sample(FEATURES, rng.randint(1, len(FEATURES)))
        yield {"room": rng.choice(tuple(_HEARING_LOOPS)), "features": ", ".join(items)}


def _prepare_feature_count(*, task_id, case):
    return Decision(fields=case, arguments={"features": case["features"]})


def _route_cases(rng, count):
    for _ in range(count):
        room, entrance = rng.choice(tuple(_ACCESS_ROUTES))
        yield {"room": room, "entrance": entrance}


def _loop_cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(_HEARING_LOOPS))}


def _request_cases(rng, count):
    for _ in range(count):
        items = rng.sample(FEATURES, rng.randint(1, len(FEATURES)))
        yield {"requirements": ", ".join(items)}


def _count_room_access_features(features):
    return f"{len(features.split(', '))} features"


def _get_room_access_route(room, entrance):
    return _ACCESS_ROUTES[room, entrance]


def _look_up_hearing_loop_type(room):
    return _HEARING_LOOPS[room]


def _format_access_request(requirements):
    return f"Could you provide the following accessibility features: {requirements}?"


SCHEMA = Schema(
    id="facilities_accessible_room",
    tools=(
        Tool(
            id="facilities_accessible_room",
            names=(
                "report_accessible_room",
                "report_selected_accessible_room",
                "return_accessible_room_choice",
                "acknowledge_room_selection",
                "show_selected_room",
                "report_accessible_room_choice",
                "echo_selected_room",
                "confirm_room_selection",
                "return_room_name",
                "report_accessibility_selection",
            ),
            descriptions=(
                "Report the selected room name without reserving it.",
                "Return the name of a selected room.",
                "Echo the supplied room name without making a reservation.",
                "Acknowledge the provided room as the selection without reserving it.",
                "Show the selected room name without booking a room.",
                "Return the supplied room name for an accessibility selection.",
                "Present the given room name as the selection without reserving it.",
                "Output the selected room name without changing room bookings.",
                "Confirm the provided room name without making a reservation.",
                "Report the supplied room name as the selected room, without a reservation.",
            ),
            parameters=(Parameter(names=("room", "room_name")),),
        ),
        Tool(
            id="get_room_access_route",
            names=("get_room_access_route",),
            descriptions=("Read the written access route to a room.",),
            parameters=(
                Parameter(("room",)),
                Parameter(("entrance",)),
            ),
        ),
        Tool(
            id="count_room_access_features",
            names=("count_room_access_features",),
            descriptions=("Count listed accessibility features in a room.",),
            parameters=(Parameter(("features",)),),
        ),
        Tool(
            id="look_up_hearing_loop_type",
            names=("look_up_hearing_loop_type",),
            descriptions=("Get the hearing loop type installed in one room.",),
            parameters=(Parameter(("room",)),),
        ),
        Tool(
            id="format_access_request",
            names=("format_access_request",),
            descriptions=("Draft an accessibility request from a feature list.",),
            parameters=(Parameter(("requirements",)),),
        ),
    ),
    tasks=(
        Task(
            id="accessibility",
            traces=(
                (
                    User(
                        (
                            "Rooms and their features are {rooms}. Select the unique room with all of these features: {requirements}.",
                            "Choose the one room in {rooms} that meets both accessibility requirements: {requirements}.",
                            "From {rooms}, select the unique room containing every required feature: {requirements}.",
                            "Which room in {rooms} has all the accessibility features {requirements}? Select it.",
                            "Choose the sole room satisfying all of {requirements} from these features: {rooms}.",
                            "Required features: {requirements}. Select the matching room from {rooms}.",
                            "Review {rooms} and choose the one room with both required features, {requirements}.",
                            "Find the uniquely qualifying room in {rooms} for accessibility requirements {requirements}.",
                            "Using {rooms}, select the room whose features include every item in {requirements}.",
                            "The accessibility requirements are {requirements}; which one room meets them in {rooms}?",
                            "Pick the only room with all of {requirements}, given these room features: {rooms}.",
                            "Identify and select the unique room meeting {requirements} from {rooms}.",
                        )
                    ),
                    Call("facilities_accessible_room"),
                    Assistant(
                        ("The selected room is {result}.", "Choose room {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_room_access_features",
            traces=(
                (
                    User(
                        (
                            "{room} lists these access features: {features}. How many are listed?",
                            "Give the number of accommodations in {room}’s list: {features}.",
                        )
                    ),
                    Call("count_room_access_features"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_access_feature_cases,
        ),
        Task(
            id="get_room_access_route",
            traces=(
                (
                    User(
                        (
                            "What step-free directions does the demo directory give from the {entrance} to {room}?",
                            "Read the written route to {room} for someone entering at the {entrance} in the sample building.",
                        )
                    ),
                    Call("get_room_access_route"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_route_cases,
        ),
        Task(
            id="look_up_hearing_loop_type",
            traces=(
                (
                    User(
                        (
                            "What kind of assistive listening loop does the sample directory list for {room}, if any?",
                            "Check the entry for {room} in the demo building and tell me which loop configuration it has.",
                        )
                    ),
                    Call("look_up_hearing_loop_type"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_loop_cases,
        ),
        Task(
            id="format_access_request",
            traces=(
                (
                    User(
                        (
                            "Draft one polite sentence asking the venue for these accommodations: {requirements}. Do not send it.",
                            "Turn this list into a one-line request for the event organizer: {requirements}.",
                        )
                    ),
                    Call("format_access_request"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_request_cases,
        ),
    ),
)


def resolve(room):
    return room


SIMULATIONS = {
    "facilities_accessible_room": (prepare, resolve),
    "count_room_access_features": (_prepare_feature_count, _count_room_access_features),
    "get_room_access_route": (direct_case, _get_room_access_route),
    "look_up_hearing_loop_type": (direct_case, _look_up_hearing_loop_type),
    "format_access_request": (direct_case, _format_access_request),
}
