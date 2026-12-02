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


SHARES = ("vegetable", "fruit", "mixed")


def _record_key(member, week):
    return int(member[2:]) + 3 * int(week[1:])


def _allocation_ref(member, week):
    return f"A-{member[2:]}-{week[1:]}"


def _has_allocation(member, week):
    return _record_key(member, week) % 5 in (1, 2, 3)


def _cases(rng, count):
    for _ in range(count):
        yield {
            "member": f"M-{rng.randint(100, 999)}",
            "week": f"W{rng.randint(1, 52):02d}",
        }


def _collection_cases(rng, count):
    for case in _cases(rng, count):
        while not _has_allocation(case["member"], case["week"]):
            case = next(_cases(rng, 1))
        yield case


def _selected_cases(rng, count):
    for case in _cases(rng, count):
        while share_choice(case["member"], case["week"]) not in SHARES:
            case = next(_cases(rng, 1))
        yield case


def _unselected_cases(rng, count):
    for _ in range(count):
        week = f"W{rng.randint(1, 52):02d}"
        member = f"M-{rng.choice(range(100, 999, 5)) + (-3 * int(week[1:]) % 5)}"
        yield {"member": member, "week": week}


def share_choice(member, week):
    key = _record_key(member, week)
    return "no share selected" if key % 5 == 0 else SHARES[key % len(SHARES)]


def allocation_entry(member, week):
    exists = _has_allocation(member, week)
    return {
        "ref": _allocation_ref(member, week) if exists else "none",
        "state": "allocated" if exists else "not allocated",
    }


def pickup_entry(member, week):
    if not _has_allocation(member, week):
        return "no allocation to collect"
    if _record_key(member, week) % 5 == 3:
        return "picked up"
    return "awaiting pickup"


def reserve_share(member, week, share):
    if _has_allocation(member, week):
        return f"Existing allocation {_allocation_ref(member, week)} kept; no duplicate created."
    selected = share_choice(member, week)
    if selected != share or share not in SHARES:
        return "No allocation made: the requested share is not the saved choice."
    return f"Allocated the {share} share as {_allocation_ref(member, week)}; pickup is still pending."


def register_collection(allocation_ref):
    parts = allocation_ref.split("-")
    if (
        len(parts) != 3
        or parts[0] != "A"
        or not all(part.isdecimal() for part in parts[1:])
    ):
        return "No pickup recorded: an allocation reference is required."
    _, identifier, week_number = parts
    member, week = f"M-{identifier}", f"W{week_number}"
    state = pickup_entry(member, week)
    if state != "awaiting pickup":
        return f"{allocation_ref}: {state}; no new pickup recorded."
    return f"Pickup recorded for {allocation_ref}."


MEMBER = Parameter(("member", "member_code", "household_id"))
WEEK = Parameter(("week", "week_code", "distribution_week"))
SIMULATIONS = {
    "choice": (direct_case, share_choice),
    "allocation": (direct_case, allocation_entry),
    "pickup": (direct_case, pickup_entry),
    "reserve": (direct_case, reserve_share),
    "collect": (direct_case, register_collection),
}

ALLOCATION_REQUEST = User(
    (
        "Set aside the box {member} chose for {week}. Leave any existing reservation in place, and ask me if the form is blank.",
        "Make sure {member} has their chosen share reserved for {week}, just once. If there's no choice saved, ask me.",
        "Please put {member}'s saved choice on the {week} allocation list, but only once. Don't guess what to reserve if it's missing.",
    )
)

SCHEMA = Schema(
    id="food_coop_member_allocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "choice",
            ("get_share_choice", "read_member_selection", "lookup_share_preference"),
            (
                "Read the member's selected share for a week.",
                "Find the share type this household chose for the given week.",
                "Show what box is on the member's selection form, if any.",
            ),
            (MEMBER, WEEK),
        ),
        Tool(
            "allocation",
            ("lookup_box_allocation", "read_share_reservation", "get_member_allotment"),
            (
                "Look up the member's weekly allocation and its reference.",
                "Find whether a box was set aside and return its record ID.",
                "Check for a reservation on the member's distribution ledger.",
            ),
            (MEMBER, WEEK),
        ),
        Tool(
            "pickup",
            ("get_pickup_state", "lookup_collection_status", "read_handoff_log"),
            (
                "Read whether the member actually collected the week's box.",
                "Find the status of the household's weekly handoff.",
                "Check the collection ledger without recording a pickup.",
            ),
            (MEMBER, WEEK),
        ),
        Tool(
            "reserve",
            (
                "ensure_weekly_allocation",
                "reserve_selected_box",
                "set_aside_member_share",
            ),
            (
                "Reserve the selected share if absent; keep any existing allocation.",
                "Set aside the chosen box without duplicating a weekly record.",
                "Write one allocation per member and week using their selected type.",
            ),
            (MEMBER, WEEK, Parameter(("share", "share_type", "box_choice"))),
        ),
        Tool(
            "collect",
            ("record_share_pickup", "log_box_handoff", "confirm_member_collection"),
            (
                "Record collection against an allocation reference, once only.",
                "Log an actual pickup on the specified reservation.",
                "Mark a reserved box as handed over; do not allocate a box.",
            ),
            (Parameter(("allocation_ref", "reservation_id", "allotment_code")),),
        ),
    ),
    tasks=(
        Task(
            "selected_type",
            (
                (
                    User(
                        (
                            "For {member} and {week}, which box did they choose?",
                            "What kind of share is on {member}'s form for {week}?",
                            "I'm reading {week}'s order sheet. What did {member} put down for a box?",
                        )
                    ),
                    Call("choice"),
                    Assistant(("Selection: {result}.", "The form shows: {result}.")),
                ),
            ),
            _cases,
        ),
        Task(
            "set_aside_status",
            (
                (
                    User(
                        (
                            "For {member} and {week}, was a box set aside? If yes, give me the record number.",
                            "Did {member} get an allotment for {week}? I need its reference if there is one.",
                            "I'm reading {week}'s packing list. Is there a reservation on file for {member}?",
                        )
                    ),
                    Call("allocation"),
                    Assistant(
                        (
                            "Packing ledger: {result.state}. Allocation reference: {result.ref}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "handoff_status",
            (
                (
                    User(
                        (
                            "For {member} and {week}, did they actually take their box home?",
                            "Has {member} collected their share for {week}, or is it still here?",
                            "I'm reading {week}'s sign-out sheet. Where do things stand for {member}?",
                        )
                    ),
                    Call("pickup"),
                    Assistant(
                        (
                            "The pickup log shows: {result}.",
                            "Collection status: {result}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "allocate_saved_choice_once",
            (
                (
                    ALLOCATION_REQUEST,
                    Call("choice", save_as="selection"),
                    Call(
                        "reserve", member="{member}", week="{week}", share="{selection}"
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _selected_cases,
        ),
        Task(
            "record_handoff",
            (
                (
                    User(
                        (
                            "I handed {member} their {week} box. Please log that on their existing reservation.",
                            "{member} has just taken their share for {week}. Can you mark that on the packing record?",
                            "Put the handoff for {member} on the {week} ledger against their reserved box. Don't add a new share.",
                        )
                    ),
                    Call("allocation", save_as="allocation"),
                    Call("collect", allocation_ref="{allocation.ref}"),
                    Assistant(("{result}",)),
                ),
            ),
            _collection_cases,
        ),
        Task(
            "choice_missing",
            (
                (
                    ALLOCATION_REQUEST,
                    Call("choice"),
                    Assistant(
                        (
                            "{member} has {result} for {week}. Which share should go on the selection form?",
                        )
                    ),
                ),
            ),
            _unselected_cases,
        ),
    ),
)
