from functools import partial
from itertools import permutations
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


STOPS = ("Barn", "Creek", "Depot", "Grove", "Mill", "Pond", "Shed")


def _route(route):
    stops = Random(f"board/{route}").sample(STOPS, 3)
    return {"order": ",".join(stops)}


def _access(route):
    stops = _route(route)["order"].split(",")
    rng = Random(f"access/{route}")
    hours = (9, 10, 11)
    closed = rng.choice(stops) if rng.randrange(3) == 0 else None
    windows = []
    for stop in stops:
        allowed = {rng.choice(hours)}
        if rng.choice((True, False)):
            allowed.add(rng.choice(hours))
        times = "/".join(map(str, sorted(allowed))) if stop != closed else "closed"
        windows.append(f"{stop}={times}")
    return {"starts": ",".join(sorted(windows))}


def _plan(order, starts, closed_policy):
    windows = dict(item.split("=") for item in starts.split(","))
    stops = order.split(",")
    closed = [stop for stop in stops if windows[stop] == "closed"]
    if closed and closed_policy == "require all":
        return {
            "sequence": "none",
            "note": f"{', '.join(closed)} closed; cannot visit every stop",
        }
    open_stops = [stop for stop in stops if stop not in closed]
    slots = {stop: tuple(map(int, windows[stop].split("/"))) for stop in open_stops}
    for candidate in permutations(open_stops):
        visits = []
        last = 8
        for stop in candidate:
            start = next((hour for hour in slots[stop] if hour > last), None)
            if start is None:
                break
            visits.append(f"{stop}@{start}")
            last = start
        else:
            return {
                "sequence": ",".join(visits),
                "note": f"Omitted {', '.join(closed)} (closed)"
                if closed
                else "all stops included",
            }
    return {"sequence": "none", "note": "no nonoverlapping access times"}


def _publish(route, sequence):
    expected = _plan(_route(route)["order"], _access(route)["starts"], "skip closed")[
        "sequence"
    ]
    if expected != "none" and sequence == expected:
        return {"status": "crew board updated"}
    return {"status": "not posted; sequence does not match current access"}


def _receipt(route, expected_order):
    order = _route(route)["order"].split(",")
    rng = Random(f"tablet/{route}")
    if rng.choice((True, False)):
        order[0], order[1] = order[1], order[0]
    synced = ",".join(order)
    return {
        "tablet": synced,
        "check": "matches" if synced == expected_order else "differs",
    }


def _cases(rng, count, *, can_publish=None):
    while count:
        route = f"R{rng.randrange(100, 1000)}"
        order = _route(route)["order"]
        starts = _access(route)["starts"]
        if can_publish is not None:
            draft = _plan(order, starts, "skip closed")
            if (draft["sequence"] != "none") != can_publish:
                continue
        yield {"route": route, "order": order, "starts": starts}
        count -= 1


ROUTE = Parameter(("route", "route_id"))
ORDER = Parameter(("order", "board_order"))
STARTS = Parameter(("starts", "allowed_hours"))

BOARD = User(
    (
        "What stop order is currently on the crew board for {route}? Don't replan it.",
        "Read the posted itinerary for {route} as it stands. I just need the stop names in order.",
        "Which stops are shown on {route}, and in what order? Use the crew board, not the tablet.",
    )
)
ACCESS = User(
    (
        "For {route}, which stops are closed and what start hours are allowed? I need those facts before I decide anything.",
        "Please pull the access restrictions for {route}; hold off on changing the posted handoff.",
        "Read the current closure and access-hour bulletin for {route}. No itinerary edits yet.",
    )
)
PROPOSE = User(
    (
        "Can {route} still hit every stop? Posted order {order}; allowed starts (hour) {starts}. Use one stop per hour. Suggest a sequence only if all stops fit; don't post it.",
        "Draft only for {route}: fit all of {order} using {starts} as the allowed starts, one visit per hour. If any stop can't fit, say why.",
        "Would every stop on {route} fit at its allowed starts? Board {order}, windows {starts}, one visit per hour. Don't skip any stops or update the board.",
    )
)
HANDOFF = User(
    (
        "On {route} ({order}), use today's bulletin to assign each open stop a different allowed hour. Skip closures and publish only if the open stops fit.",
        "Please update the crew board for {route} ({order}) if every open stop can get its own allowed hour. Check the live bulletin; leave out closures.",
        "Start from {order} for {route} and check the access bulletin. Post a new handoff only if you can fit every open stop at a different allowed hour.",
    )
)
RECEIPT = User(
    (
        "The approved order for {route} was {order}. Verify the crew tablet copied it, not just what the crew board says.",
        "The crew should have {route} in order {order}. Compare that against the tablet's copy without changing either.",
        "Can you confirm the tablet's synced sequence for {route} matches {order}? Report the tablet sequence too.",
    )
)

HANDOFF_DRAFT = (
    HANDOFF,
    Call("access", save_as="bulletin", route="{route}"),
    Call(
        "plan",
        save_as="draft",
        order="{order}",
        starts="{bulletin.starts}",
        closed_policy="skip closed",
    ),
)


SCHEMA = Schema(
    id="field_route_access_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "board",
            ("read_crew_board", "posted_stop_order"),
            (
                "Read a route's posted stop sequence.",
                "Fetch the itinerary as currently written.",
            ),
            (ROUTE,),
        ),
        Tool(
            "access",
            ("read_access_bulletin", "route_windows"),
            (
                "Get closures and allowed start hours.",
                "Read the permitted visit times for a route.",
            ),
            (ROUTE,),
        ),
        Tool(
            "plan",
            ("draft_stop_sequence", "plan_window_order"),
            (
                "Draft one visit per hour; require all or skip closed.",
                "Fit visits into access hours without posting.",
            ),
            (ORDER, STARTS, Parameter(("closed_policy", "closure_rule"))),
        ),
        Tool(
            "publish",
            ("publish_crew_handoff", "update_route_board"),
            (
                "Replace the board itinerary with a timed sequence.",
                "Apply an authorized, access-checked route handoff.",
            ),
            (ROUTE, Parameter(("sequence", "timed_stops"))),
        ),
        Tool(
            "receipt",
            ("check_tablet_receipt", "verify_synced_order"),
            (
                "Compare an expected order to the crew tablet's copy.",
                "Verify stop order using the tablet, not the board.",
            ),
            (ROUTE, Parameter(("expected_order", "approved_order"))),
        ),
    ),
    tasks=(
        Task(
            "posted_order",
            (
                (
                    BOARD,
                    Call("board", route="{route}"),
                    Assistant(("The board shows {result.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "access_bulletin",
            (
                (
                    ACCESS,
                    Call("access", route="{route}"),
                    Assistant(
                        ("Allowed start hours: {result.starts}. No board changes.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "complete_draft",
            (
                (
                    PROPOSE,
                    Call(
                        "plan",
                        order="{order}",
                        starts="{starts}",
                        closed_policy="require all",
                    ),
                    Assistant(
                        ("Draft: {result.sequence}. {result.note}. Nothing posted.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "crew_handoff",
            (
                (
                    *HANDOFF_DRAFT,
                    Call("publish", route="{route}", sequence="{draft.sequence}"),
                    Assistant(("{result.status}: {draft.sequence}. {draft.note}.",)),
                ),
            ),
            partial(_cases, can_publish=True),
        ),
        Task(
            "blocked_handoff",
            ((*HANDOFF_DRAFT, Assistant(("Nothing posted: {draft.note}.",))),),
            partial(_cases, can_publish=False),
        ),
        Task(
            "tablet_receipt",
            (
                (
                    RECEIPT,
                    Call("receipt", route="{route}", expected_order="{order}"),
                    Assistant(("Tablet: {result.tablet}. It {result.check}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "board": (direct_case, _route),
    "access": (direct_case, _access),
    "plan": (direct_case, _plan),
    "publish": (direct_case, _publish),
    "receipt": (direct_case, _receipt),
}
