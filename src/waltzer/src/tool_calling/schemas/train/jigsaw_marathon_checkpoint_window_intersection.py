"""Fit a checkpoint only where every required crew and both room records agree."""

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


def _fixtures():
    rng = Random(73109)
    briefs, calendars, rooms = {}, {}, {}
    for case, crew_sheet, room in zip(
        *(rng.sample(range(10000, 99999), 1800) for _ in range(3)), strict=True
    ):
        checkpoint, sheet, venue = f"CP{case}", f"CS{crew_sheet}", f"RM{room}"
        names = rng.sample(("Ash", "Elm", "Fir", "Oak", "Yew", "Pine"), 4)
        required = names[: rng.randint(2, 4)]
        start = rng.randrange(540, 940, 5)
        duration = rng.randint(8, 15)
        end = start + 30
        behavior = rng.choice(("fit", "touch", "short", "split", "conflict", "fit"))
        first, second = [(start - 6, end + 5)], [(start, end + 4)]
        if behavior == "touch":
            first = [(start - 15, start)]
        elif behavior == "short":
            first = [(start - 6, start + rng.randint(1, duration - 1))]
        elif behavior == "split":
            second = [(start, start + duration), (end + 5, end + 25)]
            first = [(start - 6, end + 22)]
        entries = dict(zip(required[:2], (first, second), strict=True))
        for name in required[2:]:
            entries[name] = [(start - rng.randint(1, 6), end + rng.randint(18, 24))]
        for name in names[len(required) :]:
            entries[name] = [(start - 24, start - 16)]
        booking = [(start - 8, end + rng.randint(20, 25))]
        floor = (
            [(start - 3, start + duration - 1)]
            if behavior == "conflict"
            else booking.copy()
        )
        # Some independent records have different edges without changing the qualifying windows.
        if behavior != "conflict" and rng.randrange(2):
            floor[0] = (booking[0][0] + 1, booking[0][1])
        briefs[checkpoint] = {
            "sheet": sheet,
            "room": venue,
            "required": required,
            "minutes": duration,
        }
        calendars[sheet] = entries
        rooms[venue] = {"booking": booking, "floor": floor}
    return briefs, calendars, rooms


_BRIEFS, _CALENDARS, _ROOMS = _fixtures()


def _brief(checkpoint):
    return _BRIEFS[checkpoint]


def _times(windows):
    return ", ".join(f"{lo}–{hi}" for lo, hi in windows) or "none"


def _team(sheet):
    return {
        "crews": "; ".join(
            f"{name} {_times(windows)}" for name, windows in _CALENDARS[sheet].items()
        )
    }


def _room(room):
    return {source: _times(windows) for source, windows in _ROOMS[room].items()}


def _overlap(sources, minutes):
    windows = sources[0]
    for source in sources[1:]:
        windows = [
            (max(a, c), min(b, d))
            for a, b in windows
            for c, d in source
            if min(b, d) - max(a, c) >= minutes
        ]
    return sorted(windows)


def _fit(sheet, room, teams, minutes):
    duration = int(minutes)
    if duration < 1:
        return {"status": "invalid duration"}
    crews = [_CALENDARS[sheet][name.strip()] for name in teams.split(",")]
    availability = _ROOMS[room]
    booking = _overlap([*crews, availability["booking"]], duration)
    floor = _overlap([*crews, availability["floor"]], duration)
    if booking != floor:
        return {
            "status": "conflict",
            "booking": _times(booking),
            "floor": _times(floor),
        }
    if not booking:
        return {"status": "empty"}
    return {"status": "fit", "windows": _times(booking), "first": str(booking[0][0])}


def _hold(checkpoint, start):
    brief = _brief(checkpoint)
    fit = _fit(
        brief["sheet"],
        brief["room"],
        ", ".join(brief["required"]),
        str(brief["minutes"]),
    )
    if fit.get("first") != start:
        return {"held": "no"}
    return {"held": f"{start}–{int(start) + brief['minutes']}"}


def _lookup(checkpoint):
    brief = _brief(checkpoint)
    return {**brief, "required": ", ".join(brief["required"])}


def _cases(rng, count, *, status=None):
    pool = []
    for checkpoint, brief in _BRIEFS.items():
        if status is not None:
            fit = _fit(
                brief["sheet"],
                brief["room"],
                ", ".join(brief["required"]),
                str(brief["minutes"]),
            )
            if fit["status"] != status:
                continue
        pool.append(
            {"checkpoint": checkpoint, "sheet": brief["sheet"], "room": brief["room"]}
        )
    return rng.sample(pool, count)


CHECKPOINT = Parameter(("checkpoint", "checkpoint_ref"))
SHEET = Parameter(("sheet", "crew_calendar"))
ROOM = Parameter(("room", "room_ref"))
BRIEF = Call("brief", checkpoint="{checkpoint}", save_as="brief")
FIT = Call(
    "fit",
    sheet="{brief.sheet}",
    room="{brief.room}",
    teams="{brief.required}",
    minutes="{brief.minutes}",
)
SEARCH = User(
    (
        "Find the common windows for {checkpoint}. Compare booking and floor records, but do not hold anything.",
        "Which spans work for {checkpoint}? Cross-check the two room sources; report only.",
        "For {checkpoint}, check every required crew and both room records for shared time. No reservation.",
    )
)
RESERVE = User(
    (
        "Hold the minimum-length slot at the earliest verified start for {checkpoint}, only if both room sources yield the same eligible windows.",
        "For {checkpoint}, reserve the minimum required minutes at the first valid start, but only if both room records give the same qualifying overlaps.",
        "Book the earliest start for {checkpoint} for exactly the required duration, but not if the eligible intersections differ by room source.",
    )
)
EMPTY = Assistant(("No common span meets the minimum duration; no hold was placed.",))
CONFLICT = Assistant(
    (
        "Room records disagree: booking gives {result.booking}, floor gives {result.floor}. No hold was placed.",
    )
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("brief", _lookup),
        ("crews", _team),
        ("room", _room),
        ("fit", _fit),
        ("hold", _hold),
    )
}

SCHEMA = Schema(
    id="jigsaw_marathon_checkpoint_window_intersection",
    offer_all_tools=True,
    tools=(
        Tool(
            "brief",
            ("read_checkpoint_brief", "get_checkpoint_rules"),
            (
                "Read required crews, minimum minutes, and source references.",
                "Look up checkpoint scope and duration.",
            ),
            (CHECKPOINT,),
        ),
        Tool(
            "crews",
            ("read_crew_calendar", "list_crew_windows"),
            (
                "Show crew availability by sheet, in minutes after midnight.",
                "Read the raw time spans reported by each crew.",
            ),
            (SHEET,),
        ),
        Tool(
            "room",
            ("read_room_windows", "compare_room_sources"),
            (
                "Read booking and floor availability separately.",
                "Show the two room observations without fitting crews.",
            ),
            (ROOM,),
        ),
        Tool(
            "fit",
            ("intersect_checkpoint_windows", "find_shared_checkpoint_time"),
            (
                "Compare eligible windows from both room sources using all listed crews and the minimum duration.",
                "Intersect named crews (comma-separated) with each room feed and reject spans shorter than the positive minimum.",
            ),
            (
                SHEET,
                ROOM,
                Parameter(("teams", "required_crews")),
                Parameter(("minutes", "min_duration")),
            ),
        ),
        Tool(
            "hold",
            ("hold_checkpoint_slot", "reserve_checkpoint_time"),
            (
                "Record a minimum-duration hold at the verified start minute.",
                "Book the earliest verified slot for a checkpoint.",
            ),
            (CHECKPOINT, Parameter(("start", "start_minute"))),
        ),
    ),
    tasks=(
        Task(
            "brief",
            (
                (
                    User(
                        (
                            "Who must attend {checkpoint}, and for how long?",
                            "Read the scheduling rules for {checkpoint}.",
                            "For {checkpoint}, give me the required crews and minimum time.",
                        )
                    ),
                    BRIEF,
                    Assistant(("{brief.required}; at least {brief.minutes} minutes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "crew_source",
            (
                (
                    User(
                        (
                            "Read the crew availability on sheet {sheet}.",
                            "What windows did crews report on {sheet}?",
                            "Show the unfiltered team calendar {sheet}.",
                        )
                    ),
                    Call("crews", sheet="{sheet}"),
                    Assistant(("{result.crews} (minutes after midnight).",)),
                ),
            ),
            _cases,
        ),
        Task(
            "room_sources",
            (
                (
                    User(
                        (
                            "Compare the raw room times for {room}.",
                            "What did booking and the floor report for {room}?",
                            "Show me both availability records for {room}, without using team calendars.",
                        )
                    ),
                    Call("room", room="{room}"),
                    Assistant(("Booking: {result.booking}. Floor: {result.floor}.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"find_{status}",
                ((SEARCH, BRIEF, FIT, reply),),
                partial(_cases, status=status),
            )
            for status, reply in (
                (
                    "fit",
                    Assistant(
                        (
                            "Both sources give {result.windows} (minutes after midnight). No hold was placed.",
                        )
                    ),
                ),
                ("empty", EMPTY),
                ("conflict", CONFLICT),
            )
        ),
        Task(
            "hold_verified",
            (
                (
                    RESERVE,
                    BRIEF,
                    FIT,
                    Call(
                        "hold",
                        checkpoint="{checkpoint}",
                        start="{result.first}",
                        save_as="receipt",
                    ),
                    Assistant(("Held {receipt.held} (minutes after midnight).",)),
                ),
            ),
            partial(_cases, status="fit"),
        ),
        *(
            Task(
                f"hold_{status}",
                ((RESERVE, BRIEF, FIT, reply),),
                partial(_cases, status=status),
            )
            for status, reply in (("empty", EMPTY), ("conflict", CONFLICT))
        ),
    ),
)
