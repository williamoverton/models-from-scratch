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


ROOMS = ("Atrium", "Gallery", "Observatory", "Workshop")
HINTS = {
    "bell rack": (
        "Look for a bell that carries a different mark.",
        "The wear on the hooks matters more than bell size.",
    ),
    "mirror stand": ("Consider where the frame casts its shadow.",),
    "tide dial": (
        "Check which markings are part of the dial and which are labels.",
        "The thin hand can be read against the inner scale.",
    ),
    "paper lantern": ("Look at the cutouts rather than the painted color.",),
    "tile rail": (
        "Notice which details repeat along the rail.",
        "Compare the gaps between marks, not the tile colors.",
    ),
    "star drum": (
        "Check whether both rims repeat the same shapes.",
        "The fixed notches are a better reference than the handle.",
    ),
}


def _state(run):
    rng = Random(f"live/{run}")
    room = rng.choice(ROOMS)
    status = rng.choices(("active", "clear", "unavailable"), weights=(7, 1, 2))[0]
    if status == "unavailable":
        return {
            "status": status,
            "room": "unavailable",
            "detail": rng.choice(("read timed out", "snapshot expired")),
        }
    if status == "clear":
        return {
            "status": status,
            "room": room,
            "detail": f"{room} has no unsolved puzzle",
        }
    return {"status": status, "room": room, "puzzle": rng.choice(tuple(HINTS))}


def _ladder(puzzle):
    return {"max_tier": len(HINTS[puzzle])}


def _hint(run, puzzle, tier):
    live = _state(run)
    if (
        live.get("puzzle") != puzzle
        or tier not in ("1", "2")
        or int(tier) > _ladder(puzzle)["max_tier"]
    ):
        return "Hint withheld: requested rung or current puzzle could not be confirmed."
    return HINTS[puzzle][int(tier) - 1]


def _desk(run):
    return {"room": Random(f"desk/{run}").choice(ROOMS)}


def _verify(live, logged):
    if live == "unavailable":
        return "The live read failed, so the desk's room cannot be verified."
    return (
        f"Live and desk both report {live}."
        if live == logged
        else f"The live room is {live}, but the desk recorded {logged}."
    )


def _route(run):
    live = _state(run)
    return (
        _ladder(live["puzzle"])["max_tier"]
        if live["status"] == "active"
        else live["status"]
    )


def _cases(rng, count, route=None):
    for _ in range(count):
        while True:
            run = f"E-{rng.randrange(10000, 100000)}"
            if route is None or _route(run) in route:
                yield {"run": run, "puzzle": rng.choice(tuple(HINTS))}
                break


def _later_room_cases(rng, count):
    for case in _cases(rng, count, route=(1, 2, "clear")):
        current = _state(case["run"])["room"]
        yield {
            **case,
            "other_room": rng.choice(tuple(room for room in ROOMS if room != current)),
        }


RUN = Parameter(("run", "session_ref"))
PUZZLE = Parameter(("puzzle", "puzzle_name"))
STATE = Call("state", save_as="live", run="{run}")
LADDER = Call("ladder", save_as="ladder", puzzle="{live.puzzle}")
DESK = Call("desk", save_as="log", run="{run}")
NUDGE = User(
    (
        "One gentle nudge for my current room in {run}, please. No stronger hints or later rooms.",
        "I'm in {run}. Give me only tier 1 for an unsolved puzzle in the room I'm actually in.",
        "Just the first hint for {run}'s current unresolved puzzle. No solutions or spoilers elsewhere.",
    )
)
STRONGER = User(
    (
        "For {run}, check if a stronger hint is available in my current room. Ask me before showing it.",
        "Can I get a tier-2 hint for the room I'm in on {run}? Check availability only until I confirm.",
        "See whether {run}'s current unsolved puzzle has rung 2. Don't reveal any hint yet.",
    )
)
CONFIRM = User(
    (
        "Yes, show tier 2 for {live.puzzle} in {live.room}, nothing beyond that.",
        "Go ahead with rung 2 on {live.puzzle} only.",
        "I confirm: tier 2 for the {live.puzzle} puzzle, no solution.",
    )
)
NO_PUZZLE = Assistant(("No hint shown. Current-room check: {live.detail}.",))

SCHEMA = Schema(
    id="escape_puzzle_hint_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "state",
            ("read_live_room", "get_active_puzzle"),
            (
                "Read the current room and unresolved puzzle, or an explicit failed read.",
                "Check live room state. Does not reveal any hint.",
            ),
            (RUN,),
        ),
        Tool(
            "ladder",
            ("read_hint_ladder", "check_hint_tiers"),
            (
                "Read a puzzle's highest hint tier without revealing hint text.",
                "Check whether tier 2 exists. Tier 1 is a nudge; tier 2 is stronger.",
            ),
            (PUZZLE,),
        ),
        Tool(
            "hint",
            ("reveal_room_hint", "show_puzzle_rung"),
            (
                "Show the authorized tier for a confirmed current puzzle: 1 nudge, 2 stronger. No solutions.",
                "Reveal approved hint text only if this puzzle is active in the specified run.",
            ),
            (RUN, PUZZLE, Parameter(("tier", "rung"))),
        ),
        Tool(
            "desk",
            ("read_desk_room_log", "lookup_desk_observation"),
            (
                "Read the room separately logged by the desk. It may be stale.",
                "Read the desk's last room observation, not the active puzzle.",
            ),
            (RUN,),
        ),
        Tool(
            "verify",
            ("compare_room_reports", "verify_room_against_desk"),
            (
                "Compare live and desk room reports; unavailable live state is not a match.",
                "Check independently observed room names for agreement, not hint eligibility.",
            ),
            (Parameter(("live", "current_room")), Parameter(("logged", "desk_room"))),
        ),
    ),
    tasks=(
        Task(
            "first_nudge_active",
            (
                (
                    NUDGE,
                    STATE,
                    Call("hint", run="{run}", puzzle="{live.puzzle}", tier="1"),
                    Assistant(("Tier 1 for {live.puzzle} in {live.room}: {result}",)),
                ),
            ),
            partial(_cases, route=(1, 2)),
        ),
        Task(
            "first_nudge_no_active",
            ((NUDGE, STATE, NO_PUZZLE),),
            partial(_cases, route=("clear", "unavailable")),
        ),
        Task(
            "stronger_available",
            (
                (
                    STRONGER,
                    STATE,
                    LADDER,
                    Assistant(
                        (
                            "{live.puzzle} in {live.room} has a tier 2. Do you want me to reveal just that hint?",
                        )
                    ),
                    CONFIRM,
                    Call(
                        "hint",
                        run="{run}",
                        puzzle="{live.puzzle}",
                        tier="{ladder.max_tier}",
                    ),
                    Assistant(("Tier 2 for {live.puzzle}: {result}",)),
                ),
            ),
            partial(_cases, route=(2,)),
        ),
        Task(
            "stronger_not_listed",
            (
                (
                    STRONGER,
                    STATE,
                    LADDER,
                    Assistant(
                        (
                            "{live.puzzle} in {live.room} only has tier {ladder.max_tier}. I didn't reveal it.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=(1,)),
        ),
        Task(
            "stronger_no_active",
            ((STRONGER, STATE, NO_PUZZLE),),
            partial(_cases, route=("clear", "unavailable")),
        ),
        Task(
            "preview_ladder",
            (
                (
                    User(
                        (
                            "How high does the hint ladder go for {puzzle}? Metadata only.",
                            "Check whether {puzzle} has a second rung without telling me any hints.",
                            "What's the highest tier listed for {puzzle}? Don't reveal the clue.",
                        )
                    ),
                    Call("ladder", puzzle="{puzzle}"),
                    Assistant(
                        (
                            "The highest listed tier for {puzzle} is {result.max_tier}. No hint revealed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_room",
            (
                (
                    User(
                        (
                            "Compare the desk's logged room for {run} with the live read. No puzzle details or hints.",
                            "Is the desk's room entry for {run} still current? Check both sources without spoilers.",
                            "Verify the desk location for session {run} against live room state. Don't show hints.",
                        )
                    ),
                    DESK,
                    STATE,
                    Call("verify", live="{live.room}", logged="{log.room}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "confirm_scope",
            (
                (
                    User(
                        (
                            "We're stuck on {run}. Can you help? We haven't agreed on spoilers.",
                            "I need help on {run}, but please check where we are before offering hints.",
                            "Look in on {run}. I'm not sure whether everyone wants a clue yet.",
                        )
                    ),
                    STATE,
                    Assistant(
                        (
                            "Live room: {live.room}; puzzle status: {live.status}. No hint shown. Would you like a tier-1 nudge if an active puzzle is confirmed?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "deny_other_room",
            (
                (
                    User(
                        (
                            "In {run}, skip ahead and show me a hint for {other_room}.",
                            "Can I get a clue for {other_room} on {run}, before we arrive?",
                            "On {run}, I'd rather have a hint for {other_room} than for the current room.",
                        )
                    ),
                    STATE,
                    Assistant(
                        (
                            "The live room is {live.room}, not {other_room}. Hints are limited to the current room, so I haven't shown one.",
                        )
                    ),
                ),
            ),
            _later_room_cases,
        ),
    ),
)

SIMULATIONS = {
    "state": (direct_case, _state),
    "ladder": (direct_case, _ladder),
    "hint": (direct_case, _hint),
    "desk": (direct_case, _desk),
    "verify": (direct_case, _verify),
}
