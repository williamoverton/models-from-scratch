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


def cases(rng, count):
    for _ in range(count):
        times = sorted(rng.sample(range(8 * 60, 18 * 60, 30), 4))
        cutoff = rng.randrange(times[0], times[-1])
        values = [f"{t // 60:02d}:{t % 60:02d}" for t in times]
        rng.shuffle(values)
        yield {
            "slots": ", ".join(values),
            "cutoff": f"{cutoff // 60:02d}:{cutoff % 60:02d}",
        }


def prepare(*, task_id, case):
    slot = min(t for t in case["slots"].split(", ") if t > case["cutoff"])
    return Decision(fields=case, arguments={"slot": slot})


def earlier_openings_cases(rng, count):
    for case in cases(rng, count):
        slots = case["slots"].split(", ")
        cutoff = rng.choice((case["cutoff"], rng.choice(slots), "18:30"))
        yield {"open_slots": case["slots"], "cutoff": cutoff}


def resolve_earlier_openings(open_slots, cutoff):
    return str(sum(slot < cutoff for slot in open_slots.split(", ")))


_BOOKED_TIMES = {
    "CAL-Aster": ("09:00", "10:30", "14:30", "16:00"),
    "CAL-Birch": ("08:30", "13:00", "13:30"),
    "CAL-Cedar": ("11:30", "12:30", "15:00", "17:00"),
    "CAL-Meadow": (),
}
_SAMPLE_SERVICES = {
    "bike fitting": (24, 30, 40),
    "studio induction": (12, 15, 15),
    "equipment orientation": (36, 25, 30),
    "studio tour": (6, 0, 5),
}


def later_bookings_cases(rng, count):
    for _ in range(count):
        hour, minute = divmod(rng.randrange(8 * 60, 18 * 60, 30), 60)
        yield {
            "calendar_id": rng.choice(tuple(_BOOKED_TIMES)),
            "after_time": f"{hour:02d}:{minute:02d}",
        }


def resolve_later_bookings(calendar_id, after_time):
    return (
        ", ".join(time for time in _BOOKED_TIMES[calendar_id] if time > after_time)
        or "none"
    )


def notice_cases(rng, count):
    for _ in range(count):
        yield {"service_id": rng.choice(tuple(_SAMPLE_SERVICES))}


def resolve_notice(service_id):
    return f"{_SAMPLE_SERVICES[service_id][0]} hours"


def fee_cases(rng, count):
    for _ in range(count):
        hour = rng.randint(8, 17)
        yield {
            "service_id": rng.choice(tuple(_SAMPLE_SERVICES)),
            "slot_time": f"{hour:02d}:00",
        }


def resolve_fee(service_id, slot_time):
    _, early_fee, late_fee = _SAMPLE_SERVICES[service_id]
    return f"${early_fee if slot_time < '14:00' else late_fee}.00"


SCHEMA = Schema(
    id="schedule_book_after",
    tools=(
        Tool(
            id="schedule_book_after",
            names=(
                "select_booking_slot",
                "request_appointment",
                "request_booking_time",
                "record_booking_request",
                "submit_appointment_request",
                "acknowledge_booking_slot",
                "request_selected_slot",
                "record_requested_appointment",
                "submit_booking_slot",
                "report_requested_time",
            ),
            descriptions=(
                "Record the selected appointment time in a booking request.",
                "Acknowledge an appointment time requested for booking.",
                "Return an acknowledgement of the supplied booking time.",
                "Request an appointment at the specified slot time.",
                "Record a request for the selected appointment time.",
                "Acknowledge the provided time as a booking request.",
                "Submit the specified appointment time as requested.",
                "Report the time requested for an appointment.",
                "Identify the selected slot as the requested booking time.",
                "Return the supplied slot time as a booking request.",
            ),
            parameters=(Parameter(names=("slot", "time")),),
        ),
        Tool(
            id="list_booked_times_after",
            names=("list_booked_times_after",),
            descriptions=("List booked appointments after a clock time.",),
            parameters=(Parameter(("calendar_id",)), Parameter(("after_time",))),
        ),
        Tool(
            id="get_booking_notice_hours",
            names=("get_booking_notice_hours",),
            descriptions=("Return the required advance notice for a service.",),
            parameters=(Parameter(("service_id",)),),
        ),
        Tool(
            id="preview_appointment_fee",
            names=("preview_appointment_fee",),
            descriptions=("Return the listed fee for a service at a specified time.",),
            parameters=(Parameter(("service_id",)), Parameter(("slot_time",))),
        ),
        Tool(
            id="count_openings_before",
            names=("count_openings_before",),
            descriptions=("Count candidate slots strictly before a cutoff.",),
            parameters=(Parameter(("open_slots",)), Parameter(("cutoff",))),
        ),
    ),
    tasks=(
        Task(
            id="book",
            traces=(
                (
                    User(
                        (
                            "The open slots are {slots}. Request the earliest slot strictly after {cutoff}.",
                            "From {slots}, choose and request the earliest open appointment later than {cutoff}; equal times do not count.",
                            "Request the first available time after {cutoff}, excluding the cutoff itself, from {slots}.",
                            "Among {slots}, request the earliest time greater than {cutoff}.",
                            "Choose and request the soonest slot strictly later than {cutoff}: {slots}.",
                            "Using {slots}, request the first slot beyond {cutoff}, not at it.",
                            "Which of {slots} is earliest after {cutoff}? Request it; equality is excluded.",
                            "Request the minimum available time in {slots} that exceeds {cutoff}.",
                            "Find and request the earliest appointment after {cutoff} in {slots}; the cutoff does not qualify.",
                            "The choices are {slots}; request the earliest one later than, not equal to, {cutoff}.",
                            "From the available times {slots}, request the first strictly subsequent to {cutoff}.",
                            "Please request the earliest slot in {slots} occurring strictly after {cutoff}.",
                        )
                    ),
                    Call("schedule_book_after"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="earlier_openings",
            traces=(
                (
                    User(
                        (
                            "The openings are {open_slots}. How many are strictly earlier than {cutoff}? Don’t book anything.",
                            "Count all available slots before {cutoff}, excluding that exact time. Available: {open_slots}.",
                        )
                    ),
                    Call("count_openings_before"),
                    Assistant(
                        (
                            "Earlier openings: {result}.",
                            "There are {result} openings before the cutoff.",
                        )
                    ),
                ),
            ),
            cases=earlier_openings_cases,
        ),
        Task(
            id="later_bookings",
            traces=(
                (
                    User(
                        (
                            "Which appointments in sample calendar {calendar_id} are already booked strictly after {after_time}?",
                            "For {calendar_id}, list reserved start times later than {after_time}, not available times.",
                        )
                    ),
                    Call("list_booked_times_after"),
                    Assistant(
                        (
                            "Booked times: {result}.",
                            "Times already taken past the cutoff: {result}.",
                        )
                    ),
                ),
            ),
            cases=later_bookings_cases,
        ),
        Task(
            id="notice",
            traces=(
                (
                    User(
                        (
                            "How many hours in advance does the sample booking policy require for {service_id}?",
                            "What lead time do I need before booking {service_id} in the sample schedule?",
                        )
                    ),
                    Call("get_booking_notice_hours"),
                    Assistant(
                        (
                            "Required notice: {result}.",
                            "The policy requires {result} of advance notice.",
                        )
                    ),
                ),
            ),
            cases=notice_cases,
        ),
        Task(
            id="fee",
            traces=(
                (
                    User(
                        (
                            "Check the listed price for a {service_id} slot at {slot_time}. Do not book it.",
                            "How much would {service_id} cost at {slot_time} according to the sample fee table?",
                        )
                    ),
                    Call("preview_appointment_fee"),
                    Assistant(
                        ("Listed fee: {result}.", "The slot is priced at {result}.")
                    ),
                ),
            ),
            cases=fee_cases,
        ),
    ),
)


def resolve(slot):
    return f"Booking requested for {slot}."


SIMULATIONS = {
    "schedule_book_after": (prepare, resolve),
    "count_openings_before": (direct_case, resolve_earlier_openings),
    "list_booked_times_after": (direct_case, resolve_later_bookings),
    "get_booking_notice_hours": (direct_case, resolve_notice),
    "preview_appointment_fee": (direct_case, resolve_fee),
}
