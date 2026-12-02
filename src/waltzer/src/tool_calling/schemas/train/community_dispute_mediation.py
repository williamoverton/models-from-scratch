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


# Synthetic administrative records: stage, participant A and B responses, agreed format.
RECORDS = (
    ("intake", "pending", "pending", "not agreed"),
    ("waiting for responses", "consented", "pending", "not agreed"),
    ("waiting for responses", "consented", "declined", "not agreed"),
    ("ready to schedule", "consented", "consented", "video"),
    ("ready to schedule", "consented", "consented", "in person"),
    ("closed", "consented", "consented", "video"),
    ("waiting for format agreement", "consented", "consented", "not agreed"),
    ("ready to schedule", "consented", "consented", "phone"),
)
SLOTS = ("June 8 at 10:00", "June 9 at 14:00", "June 11 at 11:00", "June 12 at 15:00")
CALENDARS = (
    ((0, 2), (1, 3)),
    ((0, 2, 3), (1, 2)),
    ((1, 2, 3), (1, 3)),
    ((0, 1), (0, 2)),
)


def _number(case_ref):
    return int(case_ref.split("-")[1])


def _record(case_ref):
    return RECORDS[_number(case_ref) % len(RECORDS)]


def _candidate_slots(number):
    first, second = CALENDARS[number // len(RECORDS) % len(CALENDARS)]
    return tuple(SLOTS[slot] for slot in first if slot in second)


def _stage(case_ref):
    return _record(case_ref)[0]


def _consent(case_ref):
    _, first, second, _ = _record(case_ref)
    return {"participant_a": first, "participant_b": second}


def _overlap(case_ref):
    slots = _candidate_slots(_number(case_ref))
    return {
        "earliest": slots[0] if slots else "none",
        "common_times": "; ".join(slots) or "none",
    }


def _format(case_ref):
    return _record(case_ref)[3]


def _reserve(case_ref, time):
    stage, consent_a, consent_b, format = _record(case_ref)
    if stage == "closed":
        return "No session booked: the case is closed."
    if not consent_a == consent_b == "consented":
        return "No session booked: both participants must consent."
    if format == "not agreed":
        return "No session booked: the participants haven't agreed on a format."
    if time not in _candidate_slots(_number(case_ref)):
        return f"No session booked: {time} is not open for both participants."
    return f"Booked {format} mediation for {time}. Session reference: MS-{_number(case_ref)}."


def _sample(rng, count, numbers):
    for _ in range(count):
        yield {"case_ref": f"CM-{rng.choice(numbers)}", "time": rng.choice(SLOTS)}


def cases(rng, count):
    yield from _sample(rng, count, range(400, 640))


def overlap_cases(rng, count):
    numbers = tuple(number for number in range(400, 640) if _candidate_slots(number))
    yield from _sample(rng, count, numbers)


CASE = Parameter(("case_ref", "case_number", "mediation_id"))

SCHEMA = Schema(
    id="community_dispute_mediation",
    tools=(
        Tool(
            "stage",
            ("read_mediation_stage", "get_case_milestone", "lookup_intake_progress"),
            (
                "Read the current administrative stage of a mediation case.",
                "Look up where a case stands in intake and scheduling.",
                "Get the recorded workflow status of a mediation case.",
            ),
            (CASE,),
        ),
        Tool(
            "consent",
            (
                "read_participant_consent",
                "get_consent_rollup",
                "check_mediation_responses",
            ),
            (
                "Read each participant's recorded consent response, including pending responses.",
                "Check which participants have consented to mediation.",
                "Look up the participation decisions on file for a case.",
            ),
            (CASE,),
        ),
        Tool(
            "overlap",
            ("find_shared_slots", "read_calendar_overlap", "find_mutual_availability"),
            (
                "Find common calendar slots for both participants without scheduling.",
                "Compare participant calendars and return times both can attend.",
                "List mutually available times without booking a session.",
            ),
            (CASE,),
        ),
        Tool(
            "format",
            (
                "read_agreed_session_format",
                "get_mediation_channel",
                "lookup_meeting_arrangement",
            ),
            (
                "Read the session format already agreed by both participants, if any.",
                "Look up whether the parties settled on video, phone or in person.",
                "Find the recorded meeting mode agreed for a case; do not select one.",
            ),
            (CASE,),
        ),
        Tool(
            "reserve",
            (
                "book_mediation_slot",
                "schedule_case_session",
                "reserve_mediation_meeting",
            ),
            (
                "Book a shared slot only on an open case with both consents and an agreed format.",
                "Schedule a session once consent, format and availability requirements are met.",
                "Reserve a meeting if both participants agreed to mediate, agreed the mode and are free.",
            ),
            (CASE, Parameter(("time", "slot", "session_time"))),
        ),
    ),
    tasks=(
        Task(
            "case_stage",
            (
                (
                    User(
                        (
                            "Where is {case_ref} in the mediation process? Just the administrative status, please.",
                            "Has {case_ref} moved beyond intake? Tell me its current stage.",
                            "I need the workflow status of {case_ref}, not the case notes.",
                        )
                    ),
                    Call("stage", case_ref="{case_ref}"),
                    Assistant(("The recorded stage for {case_ref} is {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "consent_status",
            (
                (
                    User(
                        (
                            "For {case_ref}, have both participants agreed to take part?",
                            "Whose consent, if any, is still missing on {case_ref}?",
                            "Before I coordinate {case_ref}, what response is recorded for each participant?",
                        )
                    ),
                    Call("consent", case_ref="{case_ref}"),
                    Assistant(
                        (
                            "Participant A: {result.participant_a}. Participant B: {result.participant_b}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "shared_times",
            (
                (
                    User(
                        (
                            "When are both participants in {case_ref} free? Don't put anything on the calendar.",
                            "See if the calendars for {case_ref} overlap. I only need candidate times.",
                            "What meeting times work for both people on {case_ref}? Just list them.",
                        )
                    ),
                    Call("overlap", case_ref="{case_ref}"),
                    Assistant(
                        (
                            "Times both have available: {result.common_times}. Nothing was booked.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "settled_format",
            (
                (
                    User(
                        (
                            "For {case_ref}, did they settle on phone, video or meeting in person?",
                            "Which meeting format, if any, have both people agreed on for {case_ref}?",
                            "Before I send directions for {case_ref}, what kind of session did they agree to?",
                        )
                    ),
                    Call("format", case_ref="{case_ref}"),
                    Assistant(("Recorded format for {case_ref}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "reserve_given_time",
            (
                (
                    User(
                        (
                            "Please schedule {case_ref} for {time} if the case is cleared and both can attend.",
                            "Can you put {case_ref} on the calendar for {time}? Only book if the requirements are met.",
                            "Hold {time} for the mediation in {case_ref}, provided both people consented, agreed a format and are free.",
                        )
                    ),
                    Call("reserve", case_ref="{case_ref}", time="{time}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "reserve_first_shared_time",
            (
                (
                    User(
                        (
                            "Book {case_ref} at the first time both participants are free, if the case is ready.",
                            "For {case_ref}, find the earliest time that suits both people and schedule it if cleared.",
                            "Use the first shared slot for {case_ref}. Only book if both consented and settled on a format.",
                        )
                    ),
                    Call("overlap", save_as="calendar", case_ref="{case_ref}"),
                    Call("reserve", case_ref="{case_ref}", time="{calendar.earliest}"),
                    Assistant(("{result}",)),
                ),
            ),
            overlap_cases,
        ),
    ),
)

SIMULATIONS = {
    "stage": (direct_case, _stage),
    "consent": (direct_case, _consent),
    "overlap": (direct_case, _overlap),
    "format": (direct_case, _format),
    "reserve": (direct_case, _reserve),
}
