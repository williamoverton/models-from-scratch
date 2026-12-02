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


PAIRS = (
    "Arabic–English",
    "French–English",
    "Vietnamese–English",
    "Polish–English",
    "ASL–English",
)
MODES = ("video", "on-site", "phone")
SLOTS = ("June 3 at 09:00", "June 3 at 14:00", "June 5 at 10:30", "June 5 at 15:00")
EXISTING_BOOKINGS = (
    ("May 22 at 11:00", "completed"),
    ("June 9 at 09:30", "confirmed"),
    ("June 11 at 11:00", "cancelled"),
    ("June 11 at 14:00", "confirmed"),
)
ROSTER = (
    (("IP-110", ("video", "phone")), ("IP-111", ("on-site", "video"))),
    (("IP-120", ("video", "on-site")), ("IP-121", ("on-site", "phone"))),
    (("IP-130", ("on-site", "phone")), ("IP-131", ("video", "on-site"))),
    (("IP-140", ("video", "phone")), ("IP-141", ("video", "phone"))),
    (("IP-150", ("video", "on-site")), ("IP-151", ("on-site",))),
)


def _matching(pair, modality):
    return tuple(ref for ref, modes in ROSTER[PAIRS.index(pair)] if modality in modes)


def _search(pair, modality):
    matches = _matching(pair, modality)
    return {
        "preferred": matches[0] if matches else "",
        "matches": ", ".join(matches) or "none",
    }


def _availability(interpreter, modality, slot):
    number = int(interpreter.split("-")[1])
    ordinal = SLOTS.index(slot)
    _, modes = ROSTER[number // 10 - 11][number % 10]
    if modality not in modes:
        return "this interpreter does not offer that modality"
    if (number + ordinal) % 3 == 0:
        return "unavailable"
    return "available"


def _book(interpreter, modality, slot):
    status = _availability(interpreter, modality, slot)
    if status != "available":
        return f"Not booked: {status}."
    reference = (
        f"IB-{interpreter.split('-')[1]}-{MODES.index(modality)}-{SLOTS.index(slot)}"
    )
    return f"Booked {interpreter} for {slot} ({modality}). Reference: {reference}."


def _details(booking):
    _, person, mode, time = booking.split("-")
    ordinal = int(time)
    if ordinal < len(SLOTS):
        slot, stage = SLOTS[ordinal], "confirmed"
    else:
        slot, stage = EXISTING_BOOKINGS[ordinal - len(SLOTS)]
    return {"summary": f"IP-{person}, {slot}, {MODES[int(mode)]}", "stage": stage}


def _cancel(booking):
    stage = _details(booking)["stage"]
    if stage == "cancelled":
        return f"{booking} was already cancelled. Nothing changed."
    if stage == "completed":
        return f"{booking} has already taken place and cannot be cancelled."
    return f"Booking {booking} cancelled."


def cases(rng, count):
    for _ in range(count):
        group = rng.randrange(len(PAIRS))
        interpreter = rng.choice(ROSTER[group])[0]
        yield {
            "pair": PAIRS[group],
            "modality": rng.choice(MODES),
            "interpreter": interpreter,
            "slot": rng.choice(SLOTS),
        }


def searchable_cases(rng, count):
    for case in cases(rng, count):
        if not _matching(case["pair"], case["modality"]):
            case["modality"] = "video"
        yield case


def booking_cases(rng, count):
    for _ in range(count):
        group = rng.randrange(len(ROSTER))
        interpreter, modes = rng.choice(ROSTER[group])
        modality = rng.choice(modes)
        ordinal = len(SLOTS) + rng.randrange(len(EXISTING_BOOKINGS))
        yield {
            "booking": f"IB-{interpreter.split('-')[1]}-{MODES.index(modality)}-{ordinal}"
        }


INTERPRETER = Parameter(("interpreter", "interpreter_id", "provider_ref"))
MODALITY = Parameter(("modality", "channel", "delivery_mode"))
SLOT = Parameter(("slot", "session_time", "time_block"))
BOOKING = Parameter(("booking", "booking_id", "reservation_ref"))

SCHEMA = Schema(
    id="language_interpretation_booking",
    tools=(
        Tool(
            "search",
            (
                "search_interpretation_roster",
                "find_language_providers",
                "match_interpreter_pool",
            ),
            (
                "List interpreters by language pair and modality, without checking calendars.",
                "Find providers who work in the requested languages and mode.",
                "Search roster qualifications by pair and delivery method.",
            ),
            (Parameter(("pair", "language_pair", "languages")), MODALITY),
        ),
        Tool(
            "availability",
            (
                "check_interpreter_slot",
                "read_provider_calendar",
                "check_interpreter_time",
            ),
            (
                "Check whether a specific interpreter is available at a given time and mode.",
                "Read one named provider's availability for a slot and modality.",
                "Verify a time with a particular interpreter without reserving it.",
            ),
            (INTERPRETER, MODALITY, SLOT),
        ),
        Tool(
            "book",
            (
                "book_interpreting_session",
                "reserve_interpreter_time",
                "confirm_provider_slot",
            ),
            (
                "Book a named interpreter for an available slot in the selected modality.",
                "Reserve a time and delivery mode with a specific interpreter.",
                "Create an interpreter booking if the provider can take the slot.",
            ),
            (INTERPRETER, MODALITY, SLOT),
        ),
        Tool(
            "details",
            (
                "read_interpretation_booking",
                "get_reservation_details",
                "lookup_interpreter_appointment",
            ),
            (
                "Read details and current status of a booking by reference.",
                "Look up an existing interpreting appointment without changing it.",
                "Get booked interpreter, time, mode and status from a booking ID.",
            ),
            (BOOKING,),
        ),
        Tool(
            "cancel",
            (
                "cancel_interpreting_booking",
                "release_interpreter_reservation",
                "cancel_session_by_reference",
            ),
            (
                "Cancel a confirmed interpreting session by booking ID.",
                "Release the reservation associated with an existing booking reference.",
                "Cancel a booked appointment using its confirmation number.",
            ),
            (BOOKING,),
        ),
    ),
    tasks=(
        Task(
            "qualified_providers",
            (
                (
                    User(
                        (
                            "Who handles {pair} interpretation by {modality}? I only need names or IDs, not dates.",
                            "Find interpreters who cover {pair} in {modality} mode; no need to check their calendars.",
                            "Which interpreters could I contact for {pair} ({modality})?",
                        )
                    ),
                    Call("search", pair="{pair}", modality="{modality}"),
                    Assistant(("Roster matches: {result.matches}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "named_calendar",
            (
                (
                    User(
                        (
                            "Is {interpreter} free on {slot} for an interpretation session ({modality})? Don't reserve it.",
                            "I already have {interpreter} in mind. Can they do {slot} by {modality}?",
                            "For {slot}, check {interpreter}'s availability for {modality} only.",
                        )
                    ),
                    Call(
                        "availability",
                        interpreter="{interpreter}",
                        modality="{modality}",
                        slot="{slot}",
                    ),
                    Assistant(("For {slot} ({modality}): {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "check_first_match",
            (
                (
                    User(
                        (
                            "Who on the roster can do {pair} in {modality} mode?",
                            "Give me the roster for {pair} ({modality}).",
                            "Find someone qualified for {pair} interpretation via {modality}.",
                        )
                    ),
                    Call(
                        "search", save_as="roster", pair="{pair}", modality="{modality}"
                    ),
                    Assistant(("Matches: {roster.matches}.",)),
                    User(
                        (
                            "Is the first one free on {slot}? Don't hold it yet.",
                            "Check {slot} for the first listed interpreter, same mode.",
                            "Can the first interpreter do {slot}? Just check their calendar.",
                        )
                    ),
                    Call(
                        "availability",
                        interpreter="{roster.preferred}",
                        modality="{modality}",
                        slot="{slot}",
                    ),
                    Assistant(("{roster.preferred} for {slot}: {result}.",)),
                ),
            ),
            searchable_cases,
        ),
        Task(
            "reserve_named",
            (
                (
                    User(
                        (
                            "Please book {interpreter} for {slot} ({modality}).",
                            "Reserve {slot} with {interpreter} for a {modality} session.",
                            "Go ahead with an interpreting appointment with {interpreter} on {slot} in {modality} mode.",
                        )
                    ),
                    Call(
                        "book",
                        interpreter="{interpreter}",
                        modality="{modality}",
                        slot="{slot}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_booking",
            (
                (
                    User(
                        (
                            "What is booked under {booking}? Just show me the details.",
                            "Check whether {booking} is still confirmed; leave it as is.",
                            "Before I change anything, remind me who and when for {booking}.",
                        )
                    ),
                    Call("details", booking="{booking}"),
                    Assistant(("{result.summary}. Status: {result.stage}.",)),
                ),
            ),
            booking_cases,
        ),
        Task(
            "cancel_reference",
            (
                (
                    User(
                        (
                            "We no longer need the session under {booking}. Please cancel it.",
                            "Can you release the interpreter reservation {booking}?",
                            "Don't just check {booking}; cancel that appointment, please.",
                        )
                    ),
                    Call("cancel", booking="{booking}"),
                    Assistant(("{result}",)),
                ),
            ),
            booking_cases,
        ),
    ),
)

SIMULATIONS = {
    "search": (direct_case, _search),
    "availability": (direct_case, _availability),
    "book": (direct_case, _book),
    "details": (direct_case, _details),
    "cancel": (direct_case, _cancel),
}
