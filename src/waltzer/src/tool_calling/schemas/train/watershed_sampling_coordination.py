"""Coordinate watershed visits and count administrative route coverage offline."""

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


_ROUTES = {
    "Juniper Run": ("footbridge", "north bend", "mill steps"),
    "Osprey Brook": ("west gate", "stone ford"),
    "Sedge Creek": ("boardwalk", "old gauge"),
}
_WEEKS = ("May 4", "May 11")
_VOLUNTEERS = ("Ari", "Jules", "Mina", "Noor")

# Rows are in planned start order within each route and week.
# Visit records contain logistics only, not measurements or sampling results.
_VISITS = {
    "JR-21": (
        "Juniper Run",
        "May 4",
        "footbridge",
        "Mon 09:00",
        "held",
        "kiosk",
        "Mina",
        True,
    ),
    "JR-24": (
        "Juniper Run",
        "May 4",
        "north bend",
        "Tue 14:00",
        "held",
        "mill lot",
        "Ari",
        False,
    ),
    "JR-28": (
        "Juniper Run",
        "May 4",
        "mill steps",
        "Wed 10:00",
        "canceled",
        "mill lot",
        "Noor",
        False,
    ),
    "JR-29": (
        "Juniper Run",
        "May 4",
        "footbridge",
        "Fri 10:00",
        "held",
        "kiosk",
        "Noor",
        False,
    ),
    "JR-41": (
        "Juniper Run",
        "May 11",
        "north bend",
        "Mon 08:30",
        "scheduled",
        "mill lot",
        "Jules",
        False,
    ),
    "JR-43": (
        "Juniper Run",
        "May 11",
        "footbridge",
        "Wed 09:00",
        "scheduled",
        "kiosk",
        "Mina",
        False,
    ),
    "OB-16": (
        "Osprey Brook",
        "May 4",
        "west gate",
        "Tue 09:00",
        "held",
        "west gate",
        "Jules",
        False,
    ),
    "OB-18": (
        "Osprey Brook",
        "May 4",
        "stone ford",
        "Thu 08:00",
        "held",
        "noticeboard",
        "Ari",
        True,
    ),
    "OB-32": (
        "Osprey Brook",
        "May 11",
        "stone ford",
        "Mon 08:00",
        "canceled",
        "noticeboard",
        "Ari",
        False,
    ),
    "OB-35": (
        "Osprey Brook",
        "May 11",
        "west gate",
        "Thu 09:00",
        "scheduled",
        "west gate",
        "Noor",
        False,
    ),
    "SC-12": (
        "Sedge Creek",
        "May 4",
        "boardwalk",
        "Mon 09:00",
        "canceled",
        "trail map",
        "Mina",
        False,
    ),
    "SC-26": (
        "Sedge Creek",
        "May 11",
        "old gauge",
        "Tue 10:00",
        "scheduled",
        "visitor shed",
        "Mina",
        False,
    ),
}


def _route_cases(rng, count):
    """Sample the same route-weeks for roster and coverage requests."""
    for _ in range(count):
        yield {"route": rng.choice(tuple(_ROUTES)), "week": rng.choice(_WEEKS)}


def _visit_cases(rng, count):
    """Cover held, scheduled, and canceled visits with rostered and other names."""
    for _ in range(count):
        visit = rng.choice(tuple(_VISITS))
        volunteer = rng.choice((_VISITS[visit][6], rng.choice(_VOLUNTEERS)))
        yield {"visit": visit, "volunteer": volunteer}


def _upcoming_cases(rng, count):
    """Supply route-weeks with at least one upcoming visit."""
    available = sorted(
        {
            (route, week)
            for route, week, _, _, state, *_ in _VISITS.values()
            if state == "scheduled"
        }
    )
    for _ in range(count):
        route, week = rng.choice(available)
        yield {"route": route, "week": week}


def _plan(route):
    """Read the registered coverage targets, without marking visits held."""
    return ", ".join(_ROUTES[route])


def _roster(route, week):
    """List visit records and identify the first still-scheduled visit."""
    entries = []
    upcoming = None
    for visit, (listed_route, listed_week, segment, _, state, *_) in _VISITS.items():
        if (route, week) != (listed_route, listed_week):
            continue
        entries.append(f"{visit}: {segment} ({state})")
        if upcoming is None and state == "scheduled":
            upcoming = visit
    return {
        "visits": "; ".join(entries) or "none listed",
        "upcoming": upcoming or "none",
    }


def _coverage(route, week):
    """Count each registered segment once, using only visits marked held."""
    completed = {
        segment
        for listed_route, listed_week, segment, _, state, *_ in _VISITS.values()
        if (route, week, "held") == (listed_route, listed_week, state)
    }
    targets = _ROUTES[route]
    missing = ", ".join(segment for segment in targets if segment not in completed)
    visited = sum(segment in completed for segment in targets)
    return f"{visited} of {len(targets)} visited; gaps: {missing or 'none'}"


def _visit(visit):
    """Read the meeting details and status on a specific visit card."""
    _, _, _, time, state, meet, *_ = _VISITS[visit]
    return {"state": state, "time": time, "meet": meet}


def _attendance(visit, volunteer):
    """Simulate recording a rostered volunteer's attendance for a held visit."""
    _, _, _, _, state, _, assigned, checked_in = _VISITS[visit]
    if state != "held":
        return f"{visit} is {state}, not held. Nothing was recorded."
    if volunteer != assigned:
        return f"{volunteer} isn't on the roster for {visit}. Nothing was recorded."
    if checked_in:
        return f"{volunteer} is already marked present for {visit}."
    return f"Marked {volunteer} present for {visit}."


_ROUTE = Parameter(("route", "waterway", "circuit"))
_WEEK = Parameter(("week", "week_of", "week_start"))
_VISIT = Parameter(("visit", "outing", "visit_ref"))

SCHEMA = Schema(
    id="watershed_sampling_coordination",
    tools=(
        Tool(
            "targets",
            ("read_route_targets", "list_registered_reaches", "get_segment_plan"),
            (
                "Read the route's registered segments.",
                "List coverage targets, not visits.",
                "Fetch all segments in the route plan.",
            ),
            (_ROUTE,),
        ),
        Tool(
            "roster",
            ("list_week_visits", "fetch_route_roster", "read_outing_schedule"),
            (
                "List visit IDs and status for a route-week.",
                "Show scheduled, held, and canceled outings.",
                "Read the weekly roster and next scheduled visit ID.",
            ),
            (_ROUTE, _WEEK),
        ),
        Tool(
            "coverage",
            ("summarize_visited_reaches", "get_route_coverage", "report_visit_gaps"),
            (
                "Count registered segments visited and report gaps.",
                "Summarize coverage from held visits only.",
                "Check which route targets remain unvisited.",
            ),
            (_ROUTE, _WEEK),
        ),
        Tool(
            "visit",
            ("read_visit_card", "fetch_outing_details", "get_meeting_instructions"),
            (
                "Read a visit's recorded time, status, and meeting point.",
                "Find meeting details by visit ID.",
                "Retrieve the logistical details of one outing.",
            ),
            (_VISIT,),
        ),
        Tool(
            "attendance",
            (
                "mark_volunteer_present",
                "record_outing_attendance",
                "check_in_field_volunteer",
            ),
            (
                "Record rostered attendance on a held visit.",
                "Mark an assigned volunteer present on an outing that happened.",
                "Add a presence mark for a volunteer on a held visit.",
            ),
            (_VISIT, Parameter(("volunteer", "attendee", "person"))),
        ),
    ),
    tasks=(
        Task(
            "list_route_targets",
            (
                (
                    User(
                        (
                            "Which segments are registered for the {route} circuit?",
                            "I'm making a blank route sheet for {route}. What segments go on it?",
                            "What's on the standard {route} route list, whether or not anyone has visited yet?",
                        )
                    ),
                    Call("targets", route="{route}"),
                    Assistant(("The {route} plan lists: {result}.",)),
                ),
            ),
            _route_cases,
        ),
        Task(
            "read_week_roster",
            (
                (
                    User(
                        (
                            "What visits are on the {route} roster for the week of {week}? Include canceled ones.",
                            "Send me the outing IDs and statuses for {route}, week of {week}.",
                            "Which visits appear against {route} in the week of {week}, and what's each one's status?",
                        )
                    ),
                    Call("roster", route="{route}", week="{week}"),
                    Assistant(("For the week of {week}: {result.visits}.",)),
                ),
            ),
            _route_cases,
        ),
        Task(
            "report_week_coverage",
            (
                (
                    User(
                        (
                            "How much of {route} was actually visited in the week of {week}, and what was missed?",
                            "For {route}, week of {week}, count the route segments reached and list any gaps.",
                            "Where do we still have coverage gaps on {route} for the week of {week}? Don't count planned visits.",
                        )
                    ),
                    Call("coverage", route="{route}", week="{week}"),
                    Assistant(("{route}: {result}.",)),
                ),
            ),
            _route_cases,
        ),
        Task(
            "read_visit_details",
            (
                (
                    User(
                        (
                            "What time and meeting point are on the card for {visit}, and what's its status?",
                            "Read me the meet-up details and current state for outing {visit}.",
                            "Check the logistics on visit {visit}: when, where, and whether it's still on the schedule.",
                        )
                    ),
                    Call("visit", visit="{visit}"),
                    Assistant(
                        (
                            "{visit} ({result.state}): listed for {result.time}, meeting at {result.meet}.",
                        )
                    ),
                ),
            ),
            _visit_cases,
        ),
        Task(
            "mark_attendance",
            (
                (
                    User(
                        (
                            "Please mark {volunteer} present on visit {visit} if it went ahead and they're on the list.",
                            "Add an attendance mark for {volunteer} on {visit} if the roster allows it.",
                            "Put {volunteer} down as having attended {visit}.",
                        )
                    ),
                    Call("attendance", visit="{visit}", volunteer="{volunteer}"),
                    Assistant(("{result}",)),
                ),
            ),
            _visit_cases,
        ),
        Task(
            "find_first_meetup",
            (
                (
                    User(
                        (
                            "When and where do we meet for the first still-scheduled {route} visit in the week of {week}?",
                            "Find the next active outing for {route}, week of {week}, and tell me its meeting details.",
                            "I need the meetup time and place for the earliest {route} visit that's still on for the week of {week}.",
                        )
                    ),
                    Call("roster", save_as="roster", route="{route}", week="{week}"),
                    Call("visit", visit="{roster.upcoming}"),
                    Assistant(
                        (
                            "For {roster.upcoming}, meet at {result.meet} on {result.time}.",
                        )
                    ),
                ),
            ),
            _upcoming_cases,
        ),
        Task(
            "weekly_handoff",
            (
                (
                    User(
                        (
                            "For {route}, week of {week}, give me the outing statuses and the count of segments actually visited.",
                            "I need two lines for the {route} handoff in the week of {week}: the visit roster and the coverage gaps.",
                            "For the week of {week} on {route}, show each visit's status separately from what the crew covered.",
                        )
                    ),
                    Call("roster", save_as="roster", route="{route}", week="{week}"),
                    Call("coverage", route="{route}", week="{week}"),
                    Assistant(("Visits: {roster.visits}.\nCoverage: {result}.",)),
                ),
            ),
            _route_cases,
        ),
    ),
)

SIMULATIONS = {
    "targets": (direct_case, _plan),
    "roster": (direct_case, _roster),
    "coverage": (direct_case, _coverage),
    "visit": (direct_case, _visit),
    "attendance": (direct_case, _attendance),
}
