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


# Each entry contains a recorded preference, an observation, and session allowances.
ANIMALS = {
    "Moss": (
        "snuffle mat",
        "searches slowly for hidden toys",
        ("snuffle mat", "scent trail"),
    ),
    "Pip": (
        "puzzle box",
        "revisits the same compartments",
        ("puzzle box", "snuffle mat"),
    ),
    "Nori": ("scent trail", "follows short trails", ("scent trail", "snuffle mat")),
    "Fern": ("puzzle box", "prefers a quiet spot to explore", ("puzzle box",)),
    "Tansy": ("snuffle mat", "chooses the fleece mat", ("snuffle mat", "puzzle box")),
    "Clover": ("scent trail", "likes trails along the wall", ("snuffle mat",)),
}
KITS = {
    "snuffle mat": ("SM-12", "SM-18"),
    "puzzle box": ("PB-20", "PB-23"),
    "scent trail": ("ST-32", "ST-38"),
}
CLEANING = {
    "SM-12": "clean",
    "SM-18": "awaiting cleaning",
    "PB-20": "clean",
    "PB-23": "clean",
    "ST-32": "awaiting cleaning",
    "ST-38": "clean",
}
SHIFTS = {"Mon AM": 0, "Mon PM": 1, "Tue AM": 0, "Tue PM": 1, "Wed AM": 0}
BOOKED = {("SM-12", "Mon AM"), ("PB-20", "Tue AM"), ("ST-38", "Tue PM")}


def cases(rng, count):
    """Sample overlapping animals, activities, and kit shifts for reads and reservations."""
    for _ in range(count):
        animal = rng.choice(tuple(ANIMALS))
        activity = ANIMALS[animal][0] if rng.randrange(2) else rng.choice(tuple(KITS))
        shift = rng.choice(tuple(SHIFTS))
        yield {
            "animal": animal,
            "activity": activity,
            "shift": shift,
            "kit": KITS[activity][SHIFTS[shift]],
        }


def preferences(animal):
    """Read the animal's logged play preferences without changing the plan."""
    activity, note, _ = ANIMALS[animal]
    return {"activity": activity, "note": note}


def cleaning(kit):
    """Read the kit's current cleaning state, not its calendar."""
    return CLEANING[kit]


def eligibility(animal, activity):
    """Check whether the animal's enrichment plan allows this session type."""
    if activity in ANIMALS[animal][2]:
        return "allowed by the enrichment plan"
    return "not on the approved activity list"


def availability(activity, shift):
    """Return the allocated kit and its calendar status, independent of cleaning."""
    kit = KITS[activity][SHIFTS[shift]]
    return {
        "kit": kit,
        "calendar": "already reserved" if (kit, shift) in BOOKED else "unclaimed",
    }


def reserve(animal, kit, shift):
    """Reserve the specified kit only if it is allocated, clean, free, and eligible."""
    activity = next(activity for activity, kits in KITS.items() if kit in kits)
    if activity not in ANIMALS[animal][2]:
        return f"No reservation: {activity} is not approved for {animal}."
    if kit != KITS[activity][SHIFTS[shift]]:
        return f"No reservation: {kit} isn't allocated to the {shift} shift."
    if CLEANING[kit] != "clean":
        return f"No reservation: {kit} is {CLEANING[kit]}."
    if (kit, shift) in BOOKED:
        return f"No reservation: {kit} is already reserved for {shift}."
    return f"Reserved {kit} for {animal} on {shift}."


ANIMAL = Parameter(("animal", "resident", "animal_name"))
ACTIVITY = Parameter(("activity", "play_type", "enrichment_type"))
KIT = Parameter(("kit", "equipment_id", "kit_tag"))
SHIFT = Parameter(("shift", "session", "calendar_block"))

SCHEMA = Schema(
    id="animal_shelter_enrichment",
    tools=(
        Tool(
            "preferences",
            ("read_play_preferences", "lookup_enrichment_likes", "get_activity_notes"),
            (
                "Read the resident's recorded activity preference and play note.",
                "Look up what kind of enrichment the animal has enjoyed.",
            ),
            (ANIMAL,),
        ),
        Tool(
            "cleaning",
            ("check_kit_cleaning", "read_equipment_hygiene", "lookup_cleaning_marker"),
            (
                "Read whether a specific enrichment kit is clean.",
                "Check the cleaning log for an equipment tag.",
            ),
            (KIT,),
        ),
        Tool(
            "eligibility",
            (
                "check_enrichment_eligibility",
                "verify_play_category",
                "read_activity_allowance",
            ),
            (
                "Check if an animal's plan permits an activity.",
                "Match a play type against the resident's approved activities.",
            ),
            (ANIMAL, ACTIVITY),
        ),
        Tool(
            "calendar",
            ("read_kit_calendar", "find_shift_equipment", "lookup_session_kit"),
            (
                "Find the allocated kit and its reservation status for an activity and shift.",
                "Read which kit serves a play category this shift and whether it is claimed.",
            ),
            (ACTIVITY, SHIFT),
        ),
        Tool(
            "reserve",
            ("reserve_enrichment_kit", "book_shelter_equipment", "claim_activity_kit"),
            (
                "Reserve a kit for an animal and shift after checking eligibility and kit readiness.",
                "Book the specified equipment for a resident if it can be used that shift.",
            ),
            (ANIMAL, KIT, SHIFT),
        ),
    ),
    tasks=(
        Task(
            "recorded_preference",
            (
                (
                    User(
                        (
                            "What kind of play has {animal} been enjoying lately?",
                            "Before I plan a session for {animal}, what do the play notes say they like?",
                            "Can you tell me {animal}'s favorite recorded activity and any note about it?",
                        )
                    ),
                    Call("preferences", animal="{animal}"),
                    Assistant(
                        ("{animal}: {result.activity}. Play note: {result.note}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "cleaning_check",
            (
                (
                    User(
                        (
                            "Is {kit} clean or still waiting to be cleaned?",
                            "Can you check the cleaning log for enrichment kit {kit}?",
                            "Before we use {kit}, tell me its cleaning status, not whether it's booked.",
                        )
                    ),
                    Call("cleaning", kit="{kit}"),
                    Assistant(("{kit} is {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "activity_allowed",
            (
                (
                    User(
                        (
                            "Does {animal}'s plan allow the {activity} activity?",
                            "For {animal}, is {activity} an approved choice? Don't book anything.",
                            "I know what {animal} likes; I need to know whether their plan permits {activity}.",
                        )
                    ),
                    Call("eligibility", animal="{animal}", activity="{activity}"),
                    Assistant(("For {animal}, {activity} is {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "kit_calendar_only",
            (
                (
                    User(
                        (
                            "Which kit is assigned to {activity} on {shift}, and has anyone claimed it?",
                            "Check the calendar for {activity} equipment on {shift}. I don't need it booked.",
                            "For the {shift} {activity} session, tell me the kit tag and whether it's taken.",
                        )
                    ),
                    Call("calendar", activity="{activity}", shift="{shift}"),
                    Assistant(
                        (
                            "{result.kit} is assigned to {activity} on {shift}; it's {result.calendar}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "reserve_specific_kit",
            (
                (
                    User(
                        (
                            "Please reserve kit {kit} for {animal} on {shift} if it's ready and allowed.",
                            "Book {kit} for {animal} in the {shift} slot. Let me know if there's a blocker.",
                            "Can you put {animal} down for {kit} on {shift}? Don't substitute another kit.",
                        )
                    ),
                    Call("reserve", animal="{animal}", kit="{kit}", shift="{shift}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "preferred_activity_allowed",
            (
                (
                    User(
                        (
                            "Does {animal}'s plan still allow their favorite activity?",
                            "Can {animal} do the activity they usually pick? Check the plan, but leave the calendar alone.",
                            "Find what {animal} likes most, then tell me whether it's on their allowed list.",
                        )
                    ),
                    Call("preferences", save_as="choice", animal="{animal}"),
                    Call(
                        "eligibility", animal="{animal}", activity="{choice.activity}"
                    ),
                    Assistant(
                        (
                            "{animal}'s recorded favorite is {choice.activity}; it's {result}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "shift_kit_readiness",
            (
                (
                    User(
                        (
                            "What's the cleaning status of the {activity} kit assigned to {shift}? Don't claim it.",
                            "For {activity} on {shift}, find out if the assigned kit has been cleaned.",
                            "Can you identify the {shift} kit for {activity} and check its cleaning log?",
                        )
                    ),
                    Call(
                        "calendar",
                        save_as="assigned",
                        activity="{activity}",
                        shift="{shift}",
                    ),
                    Call("cleaning", kit="{assigned.kit}"),
                    Assistant(("The assigned kit, {assigned.kit}, is {result}.",)),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "preferences": (direct_case, preferences),
    "cleaning": (direct_case, cleaning),
    "eligibility": (direct_case, eligibility),
    "calendar": (direct_case, availability),
    "reserve": (direct_case, reserve),
}
