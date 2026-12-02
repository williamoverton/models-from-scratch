"""Plan an inert equipment handoff using staffed time and the cost of moving it."""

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


ROOMS = ("Hall", "Studio", "Annex", "Lab")
SLOTS = ("09:00", "09:30", "10:00", "10:30", "11:00", "11:30")


def _handoffs():
    rng = Random(86034)
    for number in rng.sample(range(100, 999), 700):
        room = rng.choice(ROOMS)
        gear = rng.choice(("easels", "display cart", "folding riser", "speaker stand"))
        setup = rng.choice((10, 15, 20))
        transfer = rng.choice((10, 15, 20))
        slots = {
            slot: (rng.choice(ROOMS), rng.choice((0, 10, 20, 30, 40)))
            for slot in sorted(rng.sample(SLOTS, 3))
        }
        ticket = rng.choice(tuple(slots))
        floor = rng.choice(tuple(slots))
        yield f"H{number}", (room, gear, setup, transfer, slots, ticket, floor)


HANDOFFS = dict(_handoffs())


def _metrics(handoff, slot):
    room, _, setup, transfer, slots, _, _ = HANDOFFS[handoff]
    origin, staffed = slots[slot]
    moves = int(origin != room)
    return moves, setup + moves * transfer, staffed


def _options(handoff):
    room, gear, _, _, slots, _, _ = HANDOFFS[handoff]
    rows = [(slot, *_metrics(handoff, slot)) for slot in slots]
    feasible = [(moves, slot) for slot, moves, need, staffed in rows if need <= staffed]
    moves, pick = min(feasible, default=("none", "none"))
    return {
        "room": room,
        "gear": gear,
        "windows": "; ".join(
            f"{slot} {moves}move {need}min/{staffed}staff"
            for slot, moves, need, staffed in rows
        ),
        "pick": pick,
        "moves": moves,
    }


def _staff(handoff):
    slots = HANDOFFS[handoff][4]
    return {
        "minutes": "; ".join(
            f"{slot}={minutes}" for slot, (_, minutes) in slots.items()
        )
    }


def _quote(handoff, slot):
    room, _, _, _, slots, _, _ = HANDOFFS[handoff]
    moves, need, staffed = _metrics(handoff, slot)
    origin = slots[slot][0]
    return {
        "origin": origin,
        "destination": room,
        "moves": moves,
        "required": need,
        "staffed": staffed,
        "fits": "yes" if need <= staffed else "no",
    }


def _save(handoff, slot):
    options = _options(handoff)
    if slot == "none" or slot != options["pick"]:
        return {"status": "not saved"}
    return {"draft_slot": slot}


def _verify(handoff, observed_slot):
    ticket = HANDOFFS[handoff][5]
    return {
        "ticket": ticket,
        "floor": observed_slot,
        "comparison": "agree" if ticket == observed_slot else "differ",
    }


def _cases(rng, count, *, feasible=None):
    refs = [
        ref
        for ref in HANDOFFS
        if feasible is None or (_options(ref)["pick"] != "none") == feasible
    ]
    for _ in range(count):
        ref = rng.choice(refs)
        *_, slots, _, floor = HANDOFFS[ref]
        yield {"ref": ref, "slot": rng.choice(tuple(slots)), "floor": floor}


REF = Parameter(("handoff", "transition_ref"))
SLOT = Parameter(("slot", "setup_time"))
OPTIONS = Call("options", handoff="{ref}", save_as="options")
AUTHORIZE = User(
    (
        "For {ref}, save a setup draft if staff can cover the whole job. Use the fewest moves; break ties by earliest start.",
        "Draft the handoff for {ref} only if a staffed window fits. Pick the least equipment movement, then the earliest time.",
        "Schedule a draft setup for {ref}: full staff coverage, minimum moves, then earliest. Leave it alone if nothing fits.",
    )
)

SCHEMA = Schema(
    id="civic_facility_equipment_shared_transition",
    offer_all_tools=True,
    tools=(
        Tool(
            "options",
            ("setup_window_options", "compare_handoff_windows"),
            (
                "Compare setup windows by staffed minutes and moves; rank feasible ones least moves then earliest.",
                "Read setup candidates and the earliest minimum-move option that staff can cover.",
            ),
            (REF,),
        ),
        Tool(
            "staff",
            ("crew_window_minutes", "read_setup_staffing"),
            (
                "Read staffed minutes at each candidate start.",
                "List crew coverage for setup windows.",
            ),
            (REF,),
        ),
        Tool(
            "quote",
            ("quote_setup_window", "estimate_transfer_setup"),
            (
                "Estimate move and setup time for one window against staff coverage.",
                "Check a single start's transfer, setup and staffing.",
            ),
            (REF, SLOT),
        ),
        Tool(
            "save",
            ("save_setup_draft", "stage_equipment_handoff"),
            (
                "Record the feasible preferred start in a local setup draft.",
                "Save a draft handoff without changing the issued ticket.",
            ),
            (REF, SLOT),
        ),
        Tool(
            "verify",
            ("reconcile_setup_ticket", "compare_floor_setup_time"),
            (
                "Compare an observed floor setup time with the issued ticket.",
                "Check the floor team's reported start against the released record.",
            ),
            (REF, Parameter(("observed_slot", "floor_time"))),
        ),
    ),
    tasks=(
        Task(
            "stage_feasible",
            (
                (
                    AUTHORIZE,
                    OPTIONS,
                    Call("save", handoff="{ref}", slot="{options.pick}"),
                    Assistant(
                        (
                            "Drafted {options.gear} setup in {options.room} at {result.draft_slot}: {options.moves} moves. The issued ticket is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, feasible=True),
        ),
        Task(
            "leave_unstaffed",
            (
                (
                    AUTHORIZE,
                    OPTIONS,
                    Assistant(
                        (
                            "No window has enough staffed time for the move and setup. I didn't change the draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, feasible=False),
        ),
        Task(
            "preview_tradeoffs",
            (
                (
                    User(
                        (
                            "For {ref}, compare equipment moves and staff time at each setup start; don't book it.",
                            "Show the staffing and move tradeoffs for {ref}. I haven't approved a setup draft.",
                            "What setup windows work for {ref}, and how many moves does each take? Just preview.",
                        )
                    ),
                    OPTIONS,
                    Assistant(
                        (
                            "Move count and required/staffed minutes: {options.windows}. Preferred start: {options.pick}. No draft saved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_coverage",
            (
                (
                    User(
                        (
                            "How much staff time is available at each start for {ref}?",
                            "Show only the crew minutes per window for {ref}, not a setup recommendation.",
                            "I need the coverage breakdown for {ref}, without planning the move.",
                        )
                    ),
                    Call("staff", handoff="{ref}"),
                    Assistant(("Staffed minutes: {result.minutes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_specific_start",
            (
                (
                    User(
                        (
                            "Can the crew cover moving and setting up {ref} at {slot}? Don't schedule it.",
                            "Estimate the move and setup at {slot} for {ref} and tell me if staff have enough time.",
                            "Only check {slot} for {ref}: where does the equipment start, where does it go, and does the work fit?",
                        )
                    ),
                    Call("quote", handoff="{ref}", slot="{slot}"),
                    Assistant(
                        (
                            "{result.origin} to {result.destination}: {result.moves} moves, {result.required} minutes needed, {result.staffed} staffed. Fits: {result.fits}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_issued_time",
            (
                (
                    User(
                        (
                            "The floor team reported setup at {floor} for {ref}. Does that match the issued ticket?",
                            "Check my recorded start of {floor} for {ref} against the released setup ticket.",
                            "Compare the crew's observation ({floor}) with the official setup time for {ref}. Don't edit either.",
                        )
                    ),
                    Call("verify", handoff="{ref}", observed_slot="{floor}"),
                    Assistant(
                        (
                            "Floor report: {result.floor}; issued ticket: {result.ticket}. The records {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "options": (direct_case, _options),
    "staff": (direct_case, _staff),
    "quote": (direct_case, _quote),
    "save": (direct_case, _save),
    "verify": (direct_case, _verify),
}
