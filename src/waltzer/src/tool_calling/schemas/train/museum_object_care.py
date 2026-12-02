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


ZONES = ("East gallery", "Textile store", "North vault", "Study room", "West gallery")
READINGS = ((20, 48), (18, 52), (19, 61), (22, 43), (21, 37))
RESTRICTIONS = (
    "Eligible for domestic loans only",
    "Not eligible for outgoing loans while the mount is being replaced",
    "Eligible only for venues that can maintain 45–55% RH",
    "Eligible with an approved courier",
)
CONDITIONS = (
    "stable",
    "surface abrasion noted",
    "loose mount noted",
    "stable after remounting",
)


def _number(object_id):
    return int(object_id.split("-")[1])


def _open_review(number):
    if number % 3 == 0:
        return f"CR-{number} on May {10 + number % 9}"
    return "none"


def _location(object_id):
    number = _number(object_id)
    return {"zone": ZONES[number % len(ZONES)], "bay": f"B{1 + number % 8}"}


def _loan(object_id):
    return RESTRICTIONS[_number(object_id) % len(RESTRICTIONS)]


def _environment(zone):
    temperature, humidity = READINGS[ZONES.index(zone)]
    band = "within" if 45 <= humidity <= 55 else "outside"
    return (
        f"09:00 reading: {temperature} °C, {humidity}% RH ({band} the 45–55% room band)"
    )


def _review(object_id):
    number = _number(object_id)
    return {
        "finding": CONDITIONS[number % len(CONDITIONS)],
        "open_review": _open_review(number),
    }


def _schedule(object_id, slot):
    number = _number(object_id)
    pending = _open_review(number)
    if pending != "none":
        return f"No appointment added; open review: {pending}."
    return f"Booked CR-{number} for {slot}."


def _sample(rng, count, numbers):
    for _ in range(count):
        number = rng.choice(numbers)
        yield {
            "object_id": f"MO-{number}",
            "zone": ZONES[number % len(ZONES)],
            "slot": f"May {20 + rng.randrange(6)} at {rng.choice(('10:00', '14:00'))}",
        }


def cases(rng, count):
    yield from _sample(rng, count, range(1000, 1240))


def pending_cases(rng, count):
    yield from _sample(rng, count, range(1002, 1240, 3))


SCHEMA = Schema(
    id="museum_object_care",
    tools=(
        Tool(
            "location",
            ("find_object_location", "locate_accession", "read_storage_position"),
            (
                "Find an accession's current zone and bay.",
                "Look up the physical position of a collection object.",
                "Read the recorded room and bay for an accession.",
            ),
            (Parameter(("object_id", "accession", "object_ref")),),
        ),
        Tool(
            "loan",
            ("read_loan_terms", "lookup_loan_limits", "check_outgoing_rules"),
            (
                "Read outgoing loan eligibility and limits for an object.",
                "Find loan conditions for an accession.",
                "Get collection rules that apply to lending one object.",
            ),
            (Parameter(("object_id", "accession", "object_ref")),),
        ),
        Tool(
            "environment",
            ("read_zone_climate", "get_room_reading", "lookup_environment_log"),
            (
                "Read the latest temperature and humidity for a room or zone.",
                "Find the latest climate log for a named zone.",
                "Get temperature and relative humidity at a collection location.",
            ),
            (Parameter(("zone", "room", "location_name")),),
        ),
        Tool(
            "review",
            (
                "read_condition_review",
                "get_conservation_record",
                "lookup_review_status",
            ),
            (
                "Read the latest condition finding and any open review appointment.",
                "Find the recorded condition and pending review of an object.",
                "Look up the conservation assessment and any scheduled follow-up.",
            ),
            (Parameter(("object_id", "accession", "object_ref")),),
        ),
        Tool(
            "schedule",
            (
                "book_condition_review",
                "schedule_object_assessment",
                "reserve_conservation_visit",
            ),
            (
                "Book a condition review in a requested slot unless one is already open.",
                "Reserve an object assessment only if no review is pending.",
                "Schedule a conservation review without creating a duplicate appointment.",
            ),
            (
                Parameter(("object_id", "accession", "object_ref")),
                Parameter(("slot", "when", "review_time")),
            ),
        ),
    ),
    tasks=(
        Task(
            "physical_location",
            (
                (
                    User(
                        (
                            "Where is {object_id} right now? I need the room and bay.",
                            "I'm collecting {object_id} for photography. What shelf location is on record?",
                            "Which zone and bay should I go to for {object_id}?",
                        )
                    ),
                    Call("location", object_id="{object_id}"),
                    Assistant(("{object_id} is in {result.zone}, bay {result.bay}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "outgoing_loan",
            (
                (
                    User(
                        (
                            "Before I offer {object_id} to another museum, what limits apply?",
                            "I'm checking {object_id} for an outgoing loan. Are there any conditions on lending it?",
                            "What does the lending policy allow for {object_id}?",
                        )
                    ),
                    Call("loan", object_id="{object_id}"),
                    Assistant(("For {object_id}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "climate_at_object",
            (
                (
                    User(
                        (
                            "What's the latest temperature and humidity wherever {object_id} is stored?",
                            "For {object_id}, give me the climate reading from its current room.",
                            "Could you find {object_id} and check the latest temperature and RH in that room?",
                        )
                    ),
                    Call("location", save_as="position", object_id="{object_id}"),
                    Call("environment", zone="{position.zone}"),
                    Assistant(
                        ("{position.zone}, where {object_id} is held: {result}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "named_zone_reading",
            (
                (
                    User(
                        (
                            "I'm in {zone} with {object_id}. What's the latest temperature and RH here?",
                            "For the care log on {object_id}, I need the latest humidity and temperature for {zone}.",
                            "Check the latest climate reading in {zone}; that's where we're examining {object_id}.",
                        )
                    ),
                    Call("environment", zone="{zone}"),
                    Assistant(("{zone}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "last_assessment",
            (
                (
                    User(
                        (
                            "What's the last recorded condition of {object_id}, and is another review open?",
                            "For {object_id}, tell me what the conservator recorded and whether a follow-up is pending.",
                            "Could you look up the condition note and next review, if any, for {object_id}?",
                        )
                    ),
                    Call("review", object_id="{object_id}"),
                    Assistant(
                        (
                            "Last finding: {result.finding}. Open review: {result.open_review}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "book_if_needed",
            (
                (
                    User(
                        (
                            "Book a condition review for {object_id} on {slot} if there's nothing already arranged.",
                            "Please put {object_id} down for a conservation assessment on {slot}, but don't double-book it.",
                            "For {object_id}, reserve {slot} for a condition check only if no review is pending.",
                        )
                    ),
                    Call("schedule", object_id="{object_id}", slot="{slot}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "existing_review_only",
            (
                (
                    User(
                        (
                            "Has anyone already arranged a condition check for {object_id}? Don't add one.",
                            "I might open a review for {object_id} later. For now, is one already on the calendar?",
                            "Before I propose {slot}, can you tell me whether {object_id} already has a review booked?",
                        )
                    ),
                    Call("review", object_id="{object_id}"),
                    Assistant(
                        (
                            "{object_id} already has {result.open_review}. I haven't added another review.",
                        )
                    ),
                ),
            ),
            pending_cases,
        ),
    ),
)

SIMULATIONS = {
    "location": (direct_case, _location),
    "loan": (direct_case, _loan),
    "environment": (direct_case, _environment),
    "review": (direct_case, _review),
    "schedule": (direct_case, _schedule),
}
