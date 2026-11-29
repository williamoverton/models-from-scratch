from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


SCHEDULE = {
    ("Ash", "2026-11-02"): "09:00-10:00 planning; 14:00-15:00 review",
    ("Ash", "2026-11-03"): "11:00-12:00 interview",
    ("Birch", "2026-11-02"): "10:00-11:30 workshop",
    ("Birch", "2026-11-03"): "13:00-14:00 briefing",
    ("Cedar", "2026-11-02"): "No bookings",
    ("Cedar", "2026-11-03"): "15:00-16:00 training",
}


def cases(rng, count):
    for _ in range(count):
        room, day = rng.choice(tuple(SCHEDULE))
        yield {"room": room, "day": day}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(room, day):
    return f"{room} on {day}: {SCHEDULE[(room, day)]}."


_OPENING_HOURS = {
    ("Ash", "2026-11-02"): "08:00–18:00",
    ("Ash", "2026-11-03"): "08:00–20:00",
    ("Birch", "2026-11-02"): "09:00–17:00",
    ("Birch", "2026-11-03"): "08:00–17:00",
    ("Cedar", "2026-11-02"): "Closed for maintenance",
    ("Cedar", "2026-11-03"): "10:00–18:00",
}

_SETUP_NOTES = {
    "BOOK-11": "Arrange six chairs around the centre table.",
    "BOOK-26": "Put a flip chart beside the presenter’s desk.",
    "BOOK-48": "Set up three practice stations.",
    "BOOK-63": "Leave the room in its standard layout.",
}

_BOOKING_CONTACTS = {
    "Ash": "Workshops desk, ext. 210",
    "Birch": "Events desk, ext. 245",
    "Cedar": "Training desk, ext. 280",
}


def _setup_note_cases(rng, count):
    for _ in range(count):
        yield {"booking_reference": rng.choice(tuple(_SETUP_NOTES))}


def _contact_cases(rng, count):
    for _ in range(count):
        yield {"room": rng.choice(tuple(_BOOKING_CONTACTS))}


def _count_daily_booking_slots(room, day):
    schedule = SCHEDULE[room, day]
    count = 0 if schedule == "No bookings" else schedule.count("; ") + 1
    return str(count)


def _lookup_room_opening_hours(room, day):
    return _OPENING_HOURS[room, day]


def _read_booking_setup_note(booking_reference):
    return _SETUP_NOTES[booking_reference]


def _get_room_booking_contact(room):
    return _BOOKING_CONTACTS[room]


SCHEMA = Schema(
    id="facilities_room_schedule",
    tools=(
        Tool(
            id="facilities_room_schedule",
            names=(
                "get_room_schedule",
                "lookup_room_bookings",
                "find_room_schedule",
                "get_sample_room_bookings",
                "lookup_booking_schedule",
                "retrieve_room_schedule",
                "find_sample_room_bookings",
                "read_room_bookings",
                "get_daily_room_schedule",
                "lookup_room_schedule_by_date",
            ),
            descriptions=(
                "Look up a room's schedule for a date in the sample booking registry.",
                "Find sample bookings by room and date.",
                "Retrieve the sample booking schedule for a room on a given date.",
                "Return the bookings recorded for a room and day in the sample registry.",
                "Look up a room and date in the sample schedule.",
                "Find a room's daily bookings in the sample data.",
                "Read the sample room schedule for the specified date.",
                "Get the sample bookings associated with a room and day.",
                "Return a dated room schedule from the sample booking registry.",
                "Retrieve the sample schedule entry for the given room and date.",
            ),
            parameters=(
                Parameter(names=("room", "room_name")),
                Parameter(names=("day", "date")),
            ),
        ),
        Tool(
            id="lookup_room_opening_hours",
            names=("lookup_room_opening_hours",),
            descriptions=("Return operating hours rather than bookings for a day.",),
            parameters=(
                Parameter(("room",)),
                Parameter(("day",)),
            ),
        ),
        Tool(
            id="read_booking_setup_note",
            names=("read_booking_setup_note",),
            descriptions=("Read setup instructions for a booking reference.",),
            parameters=(Parameter(("booking_reference",)),),
        ),
        Tool(
            id="count_daily_booking_slots",
            names=("count_daily_booking_slots",),
            descriptions=("Count listed bookings without returning their times.",),
            parameters=(
                Parameter(("room",)),
                Parameter(("day",)),
            ),
        ),
        Tool(
            id="get_room_booking_contact",
            names=("get_room_booking_contact",),
            descriptions=("Find the booking coordinator for a room.",),
            parameters=(Parameter(("room",)),),
        ),
    ),
    tasks=(
        Task(
            id="lookup",
            traces=(
                (
                    User(
                        (
                            "What is the schedule for room {room} on {day}?",
                            "Look up bookings for {room} on {day}.",
                            "Show the sample booking schedule for {room} on {day}.",
                            "What bookings does room {room} have on {day} in the sample registry?",
                            "Find the schedule entry for {room} on {day}.",
                            "Retrieve {room}'s bookings for {day} from the sample schedule.",
                            "Check the room schedule for {room} on {day}.",
                            "Which bookings are listed for room {room} on {day}?",
                            "Give me the sample schedule for {room} dated {day}.",
                            "Read the booking registry entry for {room} on {day}.",
                            "What is booked in {room} on {day} according to the sample registry?",
                            "Get the daily schedule for room {room} on {day}.",
                        )
                    ),
                    Call("facilities_room_schedule"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_daily_booking_slots",
            traces=(
                (
                    User(
                        (
                            "How many bookings does {room} have on {day}? Just the count, no times.",
                            "Tally the reservations in the sample registry for {room} on {day}, without listing them.",
                        )
                    ),
                    Call("count_daily_booking_slots"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="lookup_room_opening_hours",
            traces=(
                (
                    User(
                        (
                            "What are the operating hours for sample room {room} on {day}, independent of reservations?",
                            "When is {room} open on {day} in the demo timetable? Do not give its bookings.",
                        )
                    ),
                    Call("lookup_room_opening_hours"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_booking_setup_note",
            traces=(
                (
                    User(
                        (
                            "What room preparation does the sample booking {booking_reference} ask for?",
                            "Read the demonstration setup instructions attached to {booking_reference}.",
                        )
                    ),
                    Call("read_booking_setup_note"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_setup_note_cases,
        ),
        Task(
            id="get_room_booking_contact",
            traces=(
                (
                    User(
                        (
                            "Which desk coordinates reservations for sample room {room}?",
                            "Who handles room bookings for {room} in the demo facilities directory?",
                        )
                    ),
                    Call("get_room_booking_contact"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_contact_cases,
        ),
    ),
)


SIMULATIONS = {
    "facilities_room_schedule": (prepare, resolve),
    "count_daily_booking_slots": (direct_case, _count_daily_booking_slots),
    "lookup_room_opening_hours": (direct_case, _lookup_room_opening_hours),
    "read_booking_setup_note": (direct_case, _read_booking_setup_note),
    "get_room_booking_contact": (direct_case, _get_room_booking_contact),
}
