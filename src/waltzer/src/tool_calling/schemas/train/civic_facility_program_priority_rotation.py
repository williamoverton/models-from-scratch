"""Rotate a fictional facility's program queue without changing confirmed bookings."""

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


PROGRAMS = ("Dance", "Chess", "Print", "Choir", "Repair", "Drama", "Drawing")


def _rounds():
    rng = Random(48561)
    for number in rng.sample(range(100, 999), 700):
        queue = rng.sample(PROGRAMS, 3)
        last, current, confirmed = (rng.choice(queue) for _ in range(3))
        ready = [program for program in queue if rng.random() < 0.63]
        board = rng.choice(queue)
        yield f"R{number}", (queue, last, ready, current, confirmed, board)


ROUNDS = dict(_rounds())


def _rotation(round_ref):
    queue, last, ready, current, _, _ = ROUNDS[round_ref]
    start = queue.index(last) + 1
    order = queue[start:] + queue[:start]
    pick = next((program for program in order if program in ready), "none")
    return {
        "next_order": "/".join(order),
        "available": "/".join(ready) or "none",
        "proposed": current,
        "first_available": pick,
    }


def _availability(round_ref):
    queue, _, ready, *_ = ROUNDS[round_ref]
    return {
        "available": "/".join(ready) or "none",
        "unavailable": "/".join(program for program in queue if program not in ready)
        or "none",
    }


def _revise(round_ref, program):
    rotation = _rotation(round_ref)
    if (
        program in ("none", rotation["proposed"])
        or program != rotation["first_available"]
    ):
        return {"status": "draft unchanged"}
    return {"proposed": program, "confirmed_changed": False}


def _published(round_ref):
    return {"confirmed": ROUNDS[round_ref][4]}


def _verify(round_ref, board_program):
    confirmed = ROUNDS[round_ref][4]
    return {
        "confirmed": confirmed,
        "board": board_program,
        "comparison": "agree" if confirmed == board_program else "differ",
    }


def _outcome(round_ref):
    result = _rotation(round_ref)
    if result["first_available"] == "none":
        return "no_availability"
    return (
        "already_first" if result["first_available"] == result["proposed"] else "revise"
    )


def _cases(rng, count, *, outcome=None):
    refs = [ref for ref in ROUNDS if outcome is None or _outcome(ref) == outcome]
    for _ in range(count):
        ref = rng.choice(refs)
        yield {"ref": ref, "board": ROUNDS[ref][5]}


REF = Parameter(("round_ref", "cycle"))
ROTATE = Call("rotation", round_ref="{ref}", save_as="rotation")
AUTO = User(
    (
        "For {ref}, update the proposal to the first available group in rotation, but only if it changes. Leave confirmed bookings alone.",
        "Bring the draft for {ref} into line with the rotation. Skip unavailable groups; change nothing if there is no new eligible pick.",
        "Use the rotating queue for {ref}. Replace only the draft allocation if a different available program comes first.",
    )
)

SCHEMA = Schema(
    id="civic_facility_program_priority_rotation",
    offer_all_tools=True,
    tools=(
        Tool(
            "rotation",
            ("rotation_snapshot", "next_priority"),
            (
                "Read next-turn order, availability and current proposal.",
                "Preview the first available program after the last turn.",
            ),
            (REF,),
        ),
        Tool(
            "availability",
            ("program_availability", "read_readiness"),
            (
                "Read which programs can use the round.",
                "List available and unavailable groups.",
            ),
            (REF,),
        ),
        Tool(
            "revise",
            ("revise_proposal", "save_round_draft"),
            (
                "Replace the proposed recipient only.",
                "Save a draft program without changing confirmed bookings.",
            ),
            (REF, Parameter(("program", "recipient"))),
        ),
        Tool(
            "published",
            ("confirmed_booking", "published_allocation"),
            (
                "Read the confirmed program, not the proposal.",
                "Fetch the published recipient for a round.",
            ),
            (REF,),
        ),
        Tool(
            "verify",
            ("compare_booking_board", "check_posted_program"),
            (
                "Compare a staff board reading with the confirmed booking.",
                "Check whether the observed board and official recipient agree.",
            ),
            (REF, Parameter(("board_program", "observed_group"))),
        ),
    ),
    tasks=(
        Task(
            "revise_if_needed",
            (
                (
                    AUTO,
                    ROTATE,
                    Call(
                        "revise",
                        round_ref="{ref}",
                        program="{rotation.first_available}",
                    ),
                    Assistant(
                        (
                            "{result.proposed} is now proposed. The confirmed booking was not changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="revise"),
        ),
        Task(
            "already_first",
            (
                (
                    AUTO,
                    ROTATE,
                    Assistant(
                        (
                            "{rotation.proposed} is already first among available programs. I left the draft alone.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="already_first"),
        ),
        Task(
            "none_available",
            (
                (
                    AUTO,
                    ROTATE,
                    Assistant(
                        (
                            "No program is available. I left the {rotation.proposed} proposal unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="no_availability"),
        ),
        Task(
            "preview_only",
            (
                (
                    User(
                        (
                            "Who would be next in {ref} if we follow the rotation? Don't save anything.",
                            "Show the next eligible pick for {ref}; I haven't approved a draft change.",
                            "Preview {ref}'s next-turn order and eligible pick before I decide on changes.",
                        )
                    ),
                    ROTATE,
                    Assistant(
                        (
                            "Next-turn order: {rotation.next_order}. First available: {rotation.first_available}. No edit made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "availability_only",
            (
                (
                    User(
                        (
                            "Who can actually use round {ref}? I'm not asking who gets priority.",
                            "Give me the available and unavailable groups for {ref}; don't rank them.",
                            "I only need the readiness list for {ref}, not a proposed recipient.",
                        )
                    ),
                    Call("availability", round_ref="{ref}"),
                    Assistant(
                        (
                            "Available: {result.available}. Unavailable: {result.unavailable}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "confirmed_only",
            (
                (
                    User(
                        (
                            "Who's officially booked for {ref}, not just penciled in?",
                            "Read the confirmed allocation for {ref}.",
                            "Which program appears on the published schedule for {ref}?",
                        )
                    ),
                    Call("published", round_ref="{ref}"),
                    Assistant(("{result.confirmed} is confirmed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_board",
            (
                (
                    User(
                        (
                            "The board for {ref} reads {board}. Does that match the confirmed booking?",
                            "Check my reading of the {ref} board, {board}, against the official booking.",
                            "I saw {board} posted for {ref}. Compare it with the confirmed record; don't edit either.",
                        )
                    ),
                    Call("verify", round_ref="{ref}", board_program="{board}"),
                    Assistant(
                        (
                            "Board: {result.board}; confirmed: {result.confirmed}. The records {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "rotation": (direct_case, _rotation),
    "availability": (direct_case, _availability),
    "revise": (direct_case, _revise),
    "published": (direct_case, _published),
    "verify": (direct_case, _verify),
}
