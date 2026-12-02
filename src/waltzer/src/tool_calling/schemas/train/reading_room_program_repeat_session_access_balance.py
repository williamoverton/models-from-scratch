"""Find the fewest draft slot changes for two topics repeated across two bands."""

from itertools import product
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

SLOTS = "123456"
ORDER = "A1/A2/B1/B2"


def _drafts():
    rng = Random(27029)
    drafts = {}
    for serial in rng.sample(range(1000, 9999), 600):
        draft = "".join(rng.sample(SLOTS, 4))
        room = {slot for slot in SLOTS if rng.random() < 0.82}
        staff = [{slot for slot in SLOTS if rng.random() < 0.67} for _ in draft]
        mode = rng.randrange(6)
        if mode in (0, 1):
            same_band = rng.choice(("123", "456"))
            other_band = "456" if same_band == "123" else "123"
            pair = rng.sample(same_band, 2)
            spare = next(slot for slot in same_band if slot not in pair)
            draft = "".join((*pair, spare, rng.choice(other_band)))
            room = set(SLOTS)
            if mode == 0:
                room.remove(
                    rng.choice([slot for slot in other_band if slot != draft[3]])
                )
            staff = [{slot, *available} for slot, available in zip(draft, staff)]
            if mode == 0:
                # Either repetition can move to the remaining open slot in the other band.
                free = next(
                    slot for slot in other_band if slot in room and slot != draft[3]
                )
                for row in staff[:2]:
                    row.add(free)
            else:
                # Both repetitions have usable slots but neither can run in the other band.
                staff[:2] = [row.intersection(same_band) for row in staff[:2]]
            if rng.random() < 0.5:
                draft = draft[2:] + draft[:2]
                staff = staff[2:] + staff[:2]
        if mode == 2:
            early, late = rng.sample("123", 2), rng.sample("456", 2)
            draft = early[0] + late[0] + early[1] + late[1]
            room.update(draft)
            for slot, row in zip(draft, staff):
                row.add(slot)
        drafts[f"D{serial}"] = (
            draft,
            "".join(sorted(room)) or "-",
            "/".join("".join(sorted(row)) or "-" for row in staff),
        )
    return drafts


DRAFTS = _drafts()


def _cases(rng, count):
    for ref in rng.sample(list(DRAFTS), count):
        yield {"ref": ref}


def _proposal(ref):
    return {"draft": DRAFTS[ref][0], "order": ORDER}


def _room(ref):
    return {"open": DRAFTS[ref][1]}


def _staff(ref):
    return {"allowed": DRAFTS[ref][2], "order": ORDER}


def _constraints(ref):
    _, room, staff = DRAFTS[ref]
    return {
        "open": room,
        "allowed": staff,
        "order": ORDER,
        "bands": "123 early; 456 late",
    }


def _least_edits(draft, room, staff):
    candidates = [
        sorted(set(row).intersection(room, SLOTS)) for row in staff.split("/")
    ]
    best = len(draft) + 1
    choices = []
    for target in product(*candidates):
        if len(set(target)) != len(draft):
            continue
        if (target[0] <= "3") == (target[1] <= "3") or (target[2] <= "3") == (
            target[3] <= "3"
        ):
            continue
        changes = sum(old != new for old, new in zip(draft, target))
        if changes < best:
            best, choices = changes, []
        if changes == best:
            choices.append("".join(target))
    if not choices:
        finding = "No draft fits all room, presenter and band constraints."
    elif best == 0:
        finding = f"No changes needed; {draft} already fits."
    elif len(choices) == 1:
        finding = (
            f"Minimum moves: {best}. Only draft {choices[0]} works at that minimum."
        )
    else:
        finding = f"Minimum moves: {best}. {len(choices)} drafts tie, including {choices[0]} and {choices[1]}."
    return {"finding": finding}


REF = Parameter(("ref", "draft_code"))
TOOLS = (
    Tool(
        "proposal",
        ("read_proposed_slots", "current_series_draft"),
        (
            "Read the draft slots for A1/A2/B1/B2.",
            "Get the four currently proposed slots in session order.",
        ),
        (REF,),
    ),
    Tool(
        "room",
        ("room_open_slots", "available_room_windows"),
        ("Read available room slot digits.", "Get room openings only."),
        (REF,),
    ),
    Tool(
        "staff",
        ("presenter_slot_limits", "read_session_availability"),
        (
            "Read presenter slots for each session.",
            "Get the four presenter availability lists in session order.",
        ),
        (REF,),
    ),
    Tool(
        "constraints",
        ("draft_slot_constraints", "room_and_presenter_windows"),
        (
            "Read room and presenter constraints and band definitions.",
            "Get both slot lists plus the early/late split.",
        ),
        (REF,),
    ),
    Tool(
        "balance",
        ("minimize_draft_edits", "balance_repeat_slots"),
        (
            "Find minimum moves with distinct allowed slots and one per topic in each band: 123/456.",
            "Compare draft, room and presenter slots to find minimum edits for one early and one late repeat per topic.",
        ),
        (
            Parameter(("draft", "proposed_slots")),
            Parameter(("room", "open_slots")),
            Parameter(("staff", "presenter_slots")),
        ),
    ),
)


def _read(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


SCHEMA = Schema(
    "reading_room_program_repeat_session_access_balance",
    TOOLS,
    (
        Task(
            "plan",
            (
                (
                    User(
                        (
                            "For {ref}, propose the fewest moves so each repeated topic runs once early and once late. Check room and presenter slots; flag ties.",
                            "How few slots must change in {ref} to give A and B one meeting in each band? Respect the slot limits and note equal options.",
                            "Find minimum edits for balanced repeats in {ref}, using the draft and both slot lists. Say if alternatives tie; don't write to the calendar.",
                        )
                    ),
                    Call("proposal", ref="{ref}", save_as="proposal"),
                    Call("constraints", ref="{ref}", save_as="limits"),
                    Call(
                        "balance",
                        draft="{proposal.draft}",
                        room="{limits.open}",
                        staff="{limits.allowed}",
                    ),
                    Assistant(
                        (
                            "{result.finding} Slot order: A1/A2/B1/B2. Calendar unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _read(
            "proposal",
            (
                "We haven't agreed to any changes for {ref}. What are the proposed slots now?",
                "Before we decide on edits, read the current four slots in draft {ref}.",
                "Show the draft assignments for {ref}, not a revised schedule.",
            ),
            "Proposed A1/A2/B1/B2 slots: {result.draft}. No calendar changes.",
        ),
        _read(
            "room",
            (
                "Which slots could the room take for {ref}? Ignore the presenters for now.",
                "Show just the room's openings for {ref}.",
                "For {ref}, I only need the unblocked room slots.",
            ),
            "Room slots (- means none): {result.open}.",
        ),
        _read(
            "staff",
            (
                "Read the available slots for each presenter in {ref}. Don't check the room yet.",
                "What times can the individual sessions in {ref} use on the presenter side?",
                "Give the presenter limits for {ref}, not the scheduled times.",
            ),
            "A1/A2/B1/B2 presenter slots (- means none): {result.allowed}.",
        ),
        _read(
            "constraints",
            (
                "Give me the room and presenter constraints for {ref}, with the band split; I'll edit the draft.",
                "Before selecting slots for {ref}, show both availability lists and which slots count as early or late.",
                "Pull room openings, presenter limits and early/late bands for {ref}; don't optimize.",
            ),
            "Room: {result.open}. Presenter slots A1/A2/B1/B2: {result.allowed}. Bands: {result.bands} (- means none).",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "proposal": (direct_case, _proposal),
    "room": (direct_case, _room),
    "staff": (direct_case, _staff),
    "constraints": (direct_case, _constraints),
    "balance": (direct_case, _least_edits),
}
