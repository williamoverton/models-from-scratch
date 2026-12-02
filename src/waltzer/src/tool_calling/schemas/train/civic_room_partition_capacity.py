"""Choose fictional room holds from signed limits and corroborated partition observations."""

from functools import partial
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


ROOMS = ("Hall", "Annex")


def _files():
    """Assign opaque docket numbers to separately generated source records."""
    rng = Random(87012)
    for number in rng.sample(range(1000, 10000), 800):
        divided = rng.randrange(18, 38)
        signed = {
            "open": divided + rng.randrange(18, 39),
            "divided": divided,
            "Annex": rng.randrange(24, 57),
            "sheet": f"S{rng.randrange(100, 1000)}",
        }
        position = rng.choice(("open", "divided"))
        observed = rng.choice(
            (
                position,
                position,
                position,
                "unrecorded",
                "divided" if position == "open" else "open",
            )
        )
        log = {"position": position, "log": f"L{rng.randrange(100, 1000)}"}
        check = {"position": observed, "check": f"C{rng.randrange(100, 1000)}"}
        yield f"D{number}", (signed, log, check, rng.randrange(22, 72))


FILES = dict(_files())


def _limits(docket):
    """Read signed Hall limits by partition position and the fixed Annex limit."""
    return FILES[docket][0]


def _log(docket):
    """Read the opening shift's partition log."""
    return FILES[docket][1]


def _check(docket):
    """Read a separately recorded floor observation."""
    return FILES[docket][2]


def _forecast(docket):
    """Read the RSVP estimate without treating it as a head count."""
    return {"estimate": FILES[docket][3]}


def _fit(docket, people):
    """Return capacity fits only when the two partition sources agree."""
    limits, log, check, _ = FILES[docket]
    if log["position"] != check["position"]:
        return None
    return tuple(
        room
        for room, capacity in (
            ("Hall", limits[log["position"]]),
            ("Annex", limits["Annex"]),
        )
        if people <= capacity
    )


def _hold(docket, room, people, sheet, log, check):
    """Simulate a hold against the cited evidence and confirmed party size."""
    limits, shift, floor, _ = FILES[docket]
    allowed = _fit(docket, int(people)) if int(people) > 0 else None
    if (sheet, log, check) != (
        limits["sheet"],
        shift["log"],
        floor["check"],
    ) or room not in (allowed or ()):
        return {"status": "not held"}
    return {"status": "held", "room": room}


def _cases(rng, count, *, outcome=None):
    """Sample overlapping dockets, confirmed counts, and room preferences."""
    n = 0
    while n < count:
        docket = rng.choice(DOCKETS)
        people = rng.randrange(15, 80)
        preferred = rng.choice(ROOMS)
        fits = _fit(docket, people)
        if fits is None:
            decision = (
                "missing" if _check(docket)["position"] == "unrecorded" else "conflict"
            )
        else:
            decision = preferred if preferred in fits else next(iter(fits), "full")
        if outcome is None or decision == outcome:
            yield {"docket": docket, "people": people, "preferred": preferred}
            n += 1


DOCKETS = tuple(FILES)
DOCKET = Parameter(("docket", "file_ref"))
SIGNED = Call("limits", docket="{docket}", save_as="limits")
LOG = Call("log", docket="{docket}", save_as="log")
CHECK = Call("check", docket="{docket}", save_as="check")
HOLD = User(
    (
        "Docket {docket}: confirmed count {people}. Hold {preferred} if it fits, or the other room if it doesn't. First check signed limits and reconcile the shift log with the floor check.",
        "For {docket}, we're {people} and prefer {preferred}, but the other room is fine. Place one practice hold only after signed limits and both partition records support it.",
        "Can you make a practice hold for {people} on {docket}? I'd take {preferred} first. Use the signed limits, and don't hold either room without an agreed floor and shift-log position.",
    )
)


def _hold_task(outcome):
    """Use one request pool for all hold decisions."""
    trace = (HOLD, SIGNED, LOG, CHECK)
    if outcome in ROOMS:
        trace += (
            Call(
                "hold",
                docket="{docket}",
                room=outcome,
                people="{people}",
                sheet="{limits.sheet}",
                log="{log.log}",
                check="{check.check}",
            ),
            Assistant(
                (
                    "{result.room}: {result.status} for {people}. Both logs show the partition {check.position}.",
                )
            ),
        )
    else:
        reply = {
            "missing": "The shift log says {log.position}, but the floor record has no position. No hold.",
            "conflict": "The shift log says {log.position} and the floor check says {check.position}. No hold.",
            "full": "Neither room fits {people} under the signed limits with the partition {check.position}. No hold.",
        }[outcome]
        trace += (Assistant((reply,)),)
    return Task(f"hold_{outcome.lower()}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="civic_room_partition_capacity",
    offer_all_tools=True,
    tools=(
        Tool(
            "limits",
            ("read_signed_limits", "get_capacity_sheet"),
            ("Read signed limits by layout.", "Get signed occupancies and sheet ref."),
            (DOCKET,),
        ),
        Tool(
            "log",
            ("read_shift_log", "get_partition_log"),
            ("Read the shift's partition entry.", "Get the logged divider position."),
            (DOCKET,),
        ),
        Tool(
            "check",
            ("read_floor_check", "get_divider_inspection"),
            (
                "Read the independent floor check.",
                "Get the inspector's partition observation.",
            ),
            (DOCKET,),
        ),
        Tool(
            "forecast",
            ("read_rsvp_forecast", "get_turnout_estimate"),
            (
                "Read estimated attendance only.",
                "Get the RSVP forecast, not a head count.",
            ),
            (DOCKET,),
        ),
        Tool(
            "hold",
            ("hold_practice_room", "place_civic_room_hold"),
            (
                "Hold a room using confirmed count and three evidence refs.",
                "Record a practice hold backed by a signed sheet, shift log and floor check.",
            ),
            (
                DOCKET,
                Parameter(("room", "space")),
                Parameter(("people", "head_count")),
                Parameter(("sheet", "signed_ref")),
                Parameter(("log", "shift_ref")),
                Parameter(("check", "floor_ref")),
            ),
        ),
    ),
    tasks=(
        *(_hold_task(outcome) for outcome in (*ROOMS, "missing", "conflict", "full")),
        Task(
            "signed_only",
            (
                (
                    User(
                        (
                            "What does the signed capacity sheet on {docket} say for both rooms?",
                            "Give me the official size limits for {docket}, including the Hall with the divider up or down.",
                            "Look up {docket}'s signed limits for both Hall layouts and the Annex; don't book anything.",
                        )
                    ),
                    SIGNED,
                    Assistant(
                        (
                            "Signed {limits.sheet}: Hall open {limits.open}, divided {limits.divided}; Annex {limits.Annex}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "recorded_position",
            (
                (
                    User(
                        (
                            "What did the opening shift log for {docket}'s divider?",
                            "Quote the shift's partition entry on {docket}; no independent check this time.",
                            "On {docket}, I only need the position recorded by the opening shift.",
                        )
                    ),
                    LOG,
                    Assistant(("Shift entry {log.log}: {log.position}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "floor_position",
            (
                (
                    User(
                        (
                            "Give me the floor inspector's partition observation for {docket}, not the opening log.",
                            "For {docket}, what did the independent floor check actually record?",
                            "Read the divider entry from the floor check on {docket} only.",
                        )
                    ),
                    CHECK,
                    Assistant(("Floor check {check.check}: {check.position}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "attendance_unknown",
            (
                (
                    User(
                        (
                            "What's the RSVP estimate on {docket}? I don't have a confirmed count yet, so no hold.",
                            "Pull the turnout forecast for {docket}. It's for planning, not a reservation.",
                            "Can you look up expected attendance on {docket}? Nobody has confirmed the head count.",
                        )
                    ),
                    Call("forecast", docket="{docket}"),
                    Assistant(
                        (
                            "Estimated turnout: {result.estimate}. That isn't a confirmed count; no hold placed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "limits": (direct_case, _limits),
    "log": (direct_case, _log),
    "check": (direct_case, _check),
    "forecast": (direct_case, _forecast),
    "hold": (direct_case, _hold),
}
