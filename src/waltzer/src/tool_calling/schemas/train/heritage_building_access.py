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


# Label, physical features, public hours, wayfinding, assistance desk, step-free access.
_ENTRANCES = {
    "AL-E": (
        "Alder Hall east door",
        "level paving, manual door",
        "10:00–16:00",
        "off Willow Lane",
        "Alder desk",
        True,
    ),
    "AL-N": (
        "Alder Hall north porch",
        "three steps, handrail",
        "11:00–15:00",
        "across the front lawn",
        "",
        False,
    ),
    "AL-W": (
        "Alder Hall west gate",
        "ramp, powered door",
        "10:00–17:00",
        "beside the walled garden",
        "Gate steward",
        True,
    ),
    "BR-E": (
        "Bramble Court east gate",
        "gravel approach, level threshold",
        "10:00–15:00",
        "through the coach yard",
        "",
        True,
    ),
    "BR-N": (
        "Bramble Court north door",
        "ramp, manual door",
        "11:00–16:00",
        "beside the old stables",
        "Court desk",
        True,
    ),
    "BR-S": (
        "Bramble Court south porch",
        "two steps, narrow doorway",
        "closed",
        "off Mill Street",
        "",
        False,
    ),
}


def _entrance_cases(rng, count):
    for _ in range(count):
        yield {"entrance": rng.choice(tuple(_ENTRANCES))}


def _arrival_cases(rng, count, entrances=tuple(_ENTRANCES)):
    for _ in range(count):
        yield {
            "entrance": rng.choice(entrances),
            "day": rng.choice(("Thursday", "Friday", "Saturday", "Sunday")),
            "time": rng.choice(("10:30", "11:30", "12:00", "13:30", "14:00", "16:00")),
        }


def _visit_cases(rng, count):
    staffed = tuple(key for key, row in _ENTRANCES.items() if row[4])
    return _arrival_cases(rng, count, staffed)


def _features(entrance):
    label, features, *_ = _ENTRANCES[entrance]
    return f"{label}: {features}."


def _opening_hours(entrance, day):
    if day == "Sunday" and entrance in ("AL-E", "BR-N"):
        return "12:00–15:00"
    if day == "Thursday" and entrance == "BR-E":
        return "closed"
    return _ENTRANCES[entrance][2]


def _is_open(entrance, day, time):
    opens, _, closes = _opening_hours(entrance, day).partition("–")
    return bool(closes) and opens <= time < closes


def _arrival(entrance, day, time):
    is_open = _is_open(entrance, day, time)
    status = f"{entrance} is {'open' if is_open else 'closed'} on {day} at {time}."
    step_free = _ENTRANCES[entrance][5]
    access = f"{entrance} {'has step-free entry' if step_free else 'requires steps'}."
    decision = "Yes" if is_open and step_free else "No"
    return {"status": status, "step_free_decision": f"{decision}. {status} {access}"}


def _location(entrance):
    label, _, _, location, *_ = _ENTRANCES[entrance]
    return f"{label} is {location}."


def _assistance(entrance):
    desk = _ENTRANCES[entrance][4]
    return {
        "desk": desk,
        "summary": f"Optional meet-at-door assistance via {desk}."
        if desk
        else "No meet-at-door service at this entrance.",
    }


def _book(entrance, desk, day, time):
    if not desk or desk != _ENTRANCES[entrance][4]:
        return "Assistance not booked: no matching desk for that entrance."
    if not _is_open(entrance, day, time):
        return f"Assistance not booked: {entrance} is closed at {time} on {day}."
    return f"{desk} will meet you at {entrance} on {day} at {time}."


SCHEMA = Schema(
    id="heritage_building_access",
    tools=(
        Tool(
            "features",
            ("door_features", "threshold_inventory"),
            (
                "List the physical entry features of one entrance.",
                "Read the threshold and door details for an entrance ID.",
            ),
            (Parameter(("entrance", "door_id")),),
        ),
        Tool(
            "arrival",
            ("entrance_arrival_check", "check_timed_door_access"),
            (
                "Check whether a specific entrance is open and allows step-free entry at a planned arrival.",
                "Report opening status and whether you can enter without steps at a given door, day and time.",
            ),
            (
                Parameter(("entrance", "entry_code")),
                Parameter(("day", "weekday")),
                Parameter(("time", "arrival_time")),
            ),
        ),
        Tool(
            "location",
            ("entrance_wayfinding", "door_approach_map"),
            (
                "Find where to approach a specific entrance.",
                "Read the landmark directions for one entrance ID.",
            ),
            (Parameter(("entrance", "entry_id")),),
        ),
        Tool(
            "assistance",
            ("door_assistance_options", "steward_lookup"),
            (
                "Find the entrance's optional assistance service and desk without booking.",
                "Read meet-at-door availability and its responsible desk.",
            ),
            (Parameter(("entrance", "access_point")),),
        ),
        Tool(
            "book",
            ("book_door_steward", "reserve_entry_assistance"),
            (
                "Arrange a steward meeting at an entrance, using its desk and visit time.",
                "Book an entrance-assistance appointment with the matching desk.",
            ),
            (
                Parameter(("entrance", "door_code")),
                Parameter(("desk", "steward_desk")),
                Parameter(("day", "visit_day")),
                Parameter(("time", "arrival_time")),
            ),
        ),
    ),
    tasks=(
        Task(
            "physical_entry",
            (
                (
                    User(
                        (
                            "What is the approach and threshold like at {entrance}?",
                            "At door {entrance}, are there steps, a ramp or a powered door?",
                            "Describe the actual door and approach surface at {entrance}.",
                        )
                    ),
                    Call("features"),
                    Assistant(("{result}",)),
                ),
            ),
            _entrance_cases,
        ),
        Task(
            "step_free_arrival",
            (
                (
                    User(
                        (
                            "Can I enter without taking stairs at {entrance} on {day} at {time}?",
                            "I need a step-free way in. Will {entrance} work for my {day} arrival at {time}?",
                            "If I get to {entrance} at {time} on {day}, can I get inside without using steps?",
                        )
                    ),
                    Call("arrival"),
                    Assistant(("{result.step_free_decision}",)),
                ),
            ),
            _arrival_cases,
        ),
        Task(
            "approach_landmark",
            (
                (
                    User(
                        (
                            "Where on the grounds do I find {entrance}?",
                            "What landmark should I head for to reach door {entrance}?",
                            "My ticket says {entrance}; where should I walk to find that door?",
                        )
                    ),
                    Call("location"),
                    Assistant(("{result}",)),
                ),
            ),
            _entrance_cases,
        ),
        Task(
            "assistance_information",
            (
                (
                    User(
                        (
                            "Does {entrance} offer someone to meet visitors? Just checking for now.",
                            "At door {entrance}, is it possible to get help coming in? Don't book it.",
                            "I may go in unassisted at {entrance}. What help is offered there if I need it?",
                        )
                    ),
                    Call("assistance"),
                    Assistant(("{result.summary}",)),
                ),
            ),
            _entrance_cases,
        ),
        Task(
            "book_visit_assistance",
            (
                (
                    User(
                        (
                            "Please have a steward meet me at {entrance} at {time} on {day}.",
                            "I'm coming on {day} at {time}; book someone to meet me at {entrance}.",
                            "Arrange door assistance for my {day} visit, at {entrance} at {time}.",
                        )
                    ),
                    Call("assistance", entrance="{entrance}", save_as="options"),
                    Call(
                        "book",
                        entrance="{entrance}",
                        desk="{options.desk}",
                        day="{day}",
                        time="{time}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _visit_cases,
        ),
        Task(
            "arrival_and_threshold",
            (
                (
                    User(
                        (
                            "Will {entrance} be open on {day} at {time}, and what is the approach like?",
                            "I'm heading to {entrance} at {time} on {day}. Will it be open, and what sort of threshold would I cross?",
                            "Check if I can get in at {entrance} on {day} at {time}, and describe the door and approach.",
                        )
                    ),
                    Call("features", entrance="{entrance}", save_as="entry"),
                    Call("arrival", entrance="{entrance}", day="{day}", time="{time}"),
                    Assistant(("{result.status} {entry}", "{entry} {result.status}")),
                ),
            ),
            _arrival_cases,
        ),
    ),
)

SIMULATIONS = {
    "features": (direct_case, _features),
    "arrival": (direct_case, _arrival),
    "location": (direct_case, _location),
    "assistance": (direct_case, _assistance),
    "book": (direct_case, _book),
}
