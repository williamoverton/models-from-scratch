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


RANGES = (("06", "04"), ("5", "6"), ("6", "8"))
LOAD_CONES = ("06", "04", "5", "6", "7", "8")


def _number(code):
    return int(code.split("-")[1])


def _cases(rng, count):
    for _ in range(count):
        yield {
            "piece": f"P-{rng.randint(100, 999)}",
            "load": f"L-{rng.randint(10, 99)}",
        }


def _blank_form_cases(rng, count):
    for case in _cases(rng, count):
        case["piece"] = f"P-{7 * rng.randint(15, 142)}"
        yield case


def recorded_range(piece):
    entry = _number(piece)
    return "not entered" if entry % 7 == 0 else "–".join(RANGES[entry % len(RANGES)])


def _volume(load):
    return 3 * (_number(load) % 11)


def remaining_volume(load):
    return {"free": str(_volume(load)), "load_ref": f"{load}-Q{1 + _number(load) % 4}"}


def _compatibility(piece, load):
    number = _number(piece)
    if number % 7 == 0:
        return False, "Unknown: the piece has no recorded cone range."
    cone_index = _number(load) % len(LOAD_CONES)
    low, high = RANGES[number % len(RANGES)]
    compatible = LOAD_CONES.index(low) <= cone_index <= LOAD_CONES.index(high)
    verdict = "Within" if compatible else "Outside"
    return (
        compatible,
        f"{verdict} the recorded {low}–{high} range: load is listed at cone {LOAD_CONES[cone_index]}.",
    )


def firing_compatibility(piece, load):
    return _compatibility(piece, load)[1]


def _required_volume(piece):
    return 4 + _number(piece) % 12


def piece_volume(piece):
    return f"{_required_volume(piece)} L"


def assign_to_load(piece, load_ref):
    load, _, _ = load_ref.rpartition("-")
    if not load.startswith("L-") or not load[2:].isdigit():
        return "Not assigned: no valid queue reference."
    if load_ref != remaining_volume(load)["load_ref"]:
        return "Not assigned: the queue reference is stale."
    number = _number(piece)
    if number % 11 == 0 and number % 7 != 0:
        assigned = ("L-30", "L-20", "L-27")[number % len(RANGES)]
        return f"{piece} is already on {assigned}; its assignment was left unchanged."
    compatible, note = _compatibility(piece, load)
    if not compatible:
        return f"Not assigned. {note}"
    needed = _required_volume(piece)
    free = _volume(load)
    if needed > free:
        return f"Not assigned: {piece} needs {needed} L and {load} has {free} L free."
    return f"{piece} added to the queue for {load}; {needed} L reserved."


PIECE = Parameter(("piece", "piece_code", "intake_id"))
LOAD = Parameter(("load", "load_code", "queue_batch"))
SIMULATIONS = {
    "range": (direct_case, recorded_range),
    "volume": (direct_case, remaining_volume),
    "fit": (direct_case, firing_compatibility),
    "assign": (direct_case, assign_to_load),
    "size": (direct_case, piece_volume),
}

SCHEMA = Schema(
    id="ceramics_studio_firing_queue",
    tools=(
        Tool(
            "range",
            (
                "get_intake_cone_range",
                "lookup_piece_firing_range",
                "read_submitted_range",
            ),
            (
                "Read the cone range entered on a piece's intake form.",
                "Look up a piece's declared firing range, without estimating it.",
                "Show the range on file for the piece, if recorded.",
            ),
            (PIECE,),
        ),
        Tool(
            "volume",
            ("get_load_free_volume", "read_queue_space", "lookup_load_capacity"),
            (
                "Return remaining volume and the current queue reference for a load.",
                "Look up the free liters and active queue record for a planned batch.",
                "Read how much space is still available on an identified load.",
            ),
            (LOAD,),
        ),
        Tool(
            "fit",
            (
                "check_load_cone_match",
                "compare_piece_to_load",
                "verify_recorded_compatibility",
            ),
            (
                "Compare the piece's declared cone range with the load's filed cone.",
                "Check recorded firing compatibility, not available volume.",
                "Say whether the batch's listed cone is within the piece's recorded range.",
            ),
            (PIECE, LOAD),
        ),
        Tool(
            "assign",
            ("queue_piece_on_load", "record_load_assignment", "add_to_batch_roster"),
            (
                "Add a piece to a compatible load with space using its current queue reference.",
                "Assign a piece on the roster if the records and free volume allow it.",
                "Reserve a place in a batch without moving existing entries or starting a firing.",
            ),
            (PIECE, Parameter(("load_ref", "queue_ref", "booking_key"))),
        ),
        Tool(
            "size",
            ("lookup_piece_volume", "read_piece_space_claim", "get_intake_volume"),
            (
                "Read the space a piece requires from the intake ledger.",
                "Return the submitted piece's space requirement in liters.",
                "Look up how much load volume this piece would use.",
            ),
            (PIECE,),
        ),
    ),
    tasks=(
        Task(
            "intake_range",
            (
                (
                    User(
                        (
                            "For piece {piece}, what's the cone range written on its form?",
                            "What range did {piece}'s owner put down at intake?",
                            "I'm doing paperwork for {piece}. Read back the firing range on the tag.",
                        )
                    ),
                    Call("range", piece="{piece}"),
                    Assistant(("The cone range on file is: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "batch_space",
            (
                (
                    User(
                        (
                            "For load {load}, how many liters are still free?",
                            "I'm doing paperwork for {load}. How much room is left on that batch?",
                            "What's the open volume on {load} before we put anything else on it?",
                        )
                    ),
                    Call("volume", load="{load}"),
                    Assistant(("{load} has {result.free} L available.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "range_match",
            (
                (
                    User(
                        (
                            "Does {piece} match {load}'s listed firing cone? I'm not asking about room.",
                            "Looking at the intake range for {piece}, is it compatible with {load} on paper?",
                            "I don't need a reservation. Is the cone listed for {load} within {piece}'s recorded range?",
                        )
                    ),
                    Call("fit", piece="{piece}", load="{load}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "piece_space",
            (
                (
                    User(
                        (
                            "For piece {piece}, how many liters did the intake desk record?",
                            "I'm doing paperwork for {piece}. How much room will it take up?",
                            "What's the space requirement for {piece} on its own?",
                        )
                    ),
                    Call("size", piece="{piece}"),
                    Assistant(("{piece} needs {result} of load volume.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "queue_when_eligible",
            (
                (
                    User(
                        (
                            "Put {piece} on {load}'s roster if the records and space allow it.",
                            "Can you reserve room for {piece} in {load}? Leave it alone if it's already on a roster.",
                            "Try adding {piece} to {load} in the queue. Don't override any capacity or compatibility checks.",
                        )
                    ),
                    Call("volume", load="{load}", save_as="capacity"),
                    Call("assign", piece="{piece}", load_ref="{capacity.load_ref}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "blank_intake_range",
            (
                (
                    User(
                        (
                            "Check the recorded range for {piece} before putting it on {load}. If the form is blank, ask me for the studio's recorded range.",
                            "Only queue {piece} on {load} with the intake range on file. If it's missing, tell me what to send.",
                            "I'd like {piece} on {load}, but don't infer a range. Check the form and ask me if nothing is entered.",
                        )
                    ),
                    Call("range", piece="{piece}"),
                    Assistant(
                        (
                            "The range for {piece} is {result}. What cone range should the studio have on file? I haven't assigned it to {load}.",
                        )
                    ),
                ),
            ),
            _blank_form_cases,
        ),
    ),
)
