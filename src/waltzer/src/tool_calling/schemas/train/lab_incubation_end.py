from datetime import datetime, timedelta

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
        start = datetime(2026, 1, 1) + timedelta(minutes=30 * rng.randrange(365 * 48))
        yield {
            "start": start.strftime("%Y-%m-%d %H:%M"),
            "minutes": str(rng.choice((30, 45, 60, 90, 120, 180, 360))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(start, minutes):
    end = datetime.strptime(start, "%Y-%m-%d %H:%M") + timedelta(minutes=int(minutes))
    return end.strftime("%Y-%m-%d %H:%M")


BOOKING_WINDOWS = {
    "B-108": "2026-05-14 09:00–10:30 UTC",
    "B-121": "2026-05-14 14:00–16:00 UTC",
    "B-162": "2026-06-02 11:30–12:00 UTC",
    "B-224": "2026-06-09 08:30–10:30 UTC",
    "B-343": "2026-06-10 13:15–14:00 UTC",
    "B-694": "2026-06-15 15:00–17:15 UTC",
}


def cases_duration_format(rng, count):
    for _ in range(count):
        yield {"minutes": str(rng.randrange(0, 361, 5))}


def resolve_duration_format(minutes):
    hours, remainder = divmod(int(minutes), 60)
    hour_unit = "hour" if hours == 1 else "hours"
    minute_unit = "minute" if remainder == 1 else "minutes"
    return f"{hours} {hour_unit} {remainder} {minute_unit}"


def cases_booking_window(rng, count):
    for _ in range(count):
        yield {"booking_id": rng.choice(tuple(BOOKING_WINDOWS))}


def resolve_booking_window(booking_id):
    return BOOKING_WINDOWS[booking_id]


def cases_start_date(rng, count):
    for case in cases(rng, count):
        yield {"start_utc": case["start"]}


def resolve_start_date(start_utc):
    return datetime.fromisoformat(start_utc).date().isoformat()


def cases_empty_slots(rng, count):
    for _ in range(count):
        yield {
            "slot_statuses": ", ".join(
                rng.choices(("occupied", "available"), k=rng.randint(4, 12))
            )
        }


def resolve_empty_slots(slot_statuses):
    return str(slot_statuses.split(", ").count("available"))


SCHEMA = Schema(
    id="lab_incubation_end",
    tools=(
        Tool(
            id="lab_incubation_end",
            names=(
                "calculate_incubation_end",
                "add_incubation_minutes",
                "compute_incubation_end_time",
                "find_incubation_end_timestamp",
                "calculate_incubation_finish",
                "add_minutes_to_incubation_start",
                "determine_incubation_end_time",
                "compute_incubation_finish_time",
                "find_incubation_completion_time",
                "calculate_incubation_end_timestamp",
            ),
            descriptions=(
                "Add elapsed minutes to the incubation start timestamp.",
                "Calculate the end timestamp for an incubation.",
                "Find the incubation end date and time by adding the duration in minutes to its start.",
                "Compute the UTC incubation finish time from its start and elapsed minutes.",
                "Determine when incubation ends by adding the specified minutes to the start timestamp.",
                "Add the incubation duration in minutes to the UTC start time.",
                "Calculate the end date and time for a given incubation start and duration.",
                "Return the timestamp reached after the specified incubation minutes have elapsed.",
                "Find the UTC completion timestamp for an incubation of the given duration.",
                "Compute the incubation end timestamp from a start date and time and a minute count.",
            ),
            parameters=(
                Parameter(names=("start", "start_time")),
                Parameter(names=("minutes", "duration_minutes")),
            ),
        ),
        Tool(
            id="lookup_incubator_booking",
            names=("lookup_incubator_booking",),
            descriptions=("Return the reserved time window for a booking ID.",),
            parameters=(Parameter(("booking_id",)),),
        ),
        Tool(
            id="format_incubation_duration",
            names=("format_incubation_duration",),
            descriptions=("Express elapsed minutes as hours and remaining minutes.",),
            parameters=(Parameter(("minutes",)),),
        ),
        Tool(
            id="get_incubation_start_date",
            names=("get_incubation_start_date",),
            descriptions=(
                "Extract the UTC calendar date from an incubation start timestamp.",
            ),
            parameters=(Parameter(("start_utc",)),),
        ),
        Tool(
            id="count_incubator_slots",
            names=("count_incubator_slots",),
            descriptions=("Count the unoccupied positions in an incubator tray.",),
            parameters=(Parameter(("slot_statuses",)),),
        ),
    ),
    tasks=(
        Task(
            id="end",
            traces=(
                (
                    User(
                        (
                            "Incubation starts at {start} UTC and lasts {minutes} minutes. What is the end time in UTC?",
                            "Add {minutes} elapsed minutes to the incubation start {start} UTC. Give the end date and time in UTC.",
                            "Calculate the UTC end date and time for incubation beginning {start} UTC and lasting {minutes} minutes.",
                            "A {minutes}-minute incubation begins at {start} UTC. When does it finish, in UTC?",
                            "What UTC timestamp is {minutes} elapsed minutes after the incubation begins at {start} UTC?",
                            "From the incubation start of {start} UTC, advance {minutes} minutes and report the end date and time in UTC.",
                            "The incubation starts {start} UTC. Find its UTC finishing date and time after {minutes} minutes.",
                            "Which UTC date and time falls {minutes} minutes after the incubation start at {start} UTC?",
                            "Determine when incubation ends in UTC if it runs for {minutes} minutes starting at {start} UTC.",
                            "Starting at {start} UTC, an incubation runs {minutes} elapsed minutes. State its UTC end timestamp.",
                            "Add the {minutes}-minute incubation duration to {start} UTC and return the resulting date and time in UTC.",
                            "At what UTC date and time does a {minutes}-minute incubation starting {start} UTC end?",
                        )
                    ),
                    Call("lab_incubation_end"),
                    Assistant(("It ends at {result} UTC.", "End: {result} UTC.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="duration_format",
            traces=(
                (
                    User(
                        (
                            "The log shows an elapsed duration of {minutes} minutes. Express it in hours and remaining minutes.",
                            "Rewrite {minutes} elapsed minutes as whole hours plus leftover minutes. No clock time is needed.",
                        )
                    ),
                    Call("format_incubation_duration"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_duration_format,
        ),
        Task(
            id="booking_window",
            traces=(
                (
                    User(
                        (
                            "Which time window is reserved in the sample equipment calendar for booking {booking_id}?",
                            "Look up the booked interval for {booking_id}. Do not calculate an end time from a duration.",
                        )
                    ),
                    Call("lookup_incubator_booking"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_booking_window,
        ),
        Task(
            id="start_date",
            traces=(
                (
                    User(
                        (
                            "What is the UTC calendar date, without the time, of the recorded start {start_utc} UTC?",
                            "Extract just the start date from the log timestamp {start_utc} UTC, in YYYY-MM-DD format.",
                        )
                    ),
                    Call("get_incubation_start_date"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_start_date,
        ),
        Task(
            id="empty_slots",
            traces=(
                (
                    User(
                        (
                            "How many tray positions are unoccupied in this sample equipment log? {slot_statuses}.",
                            "Count the available entries in the tray inventory: {slot_statuses}. Ignore occupied positions.",
                        )
                    ),
                    Call("count_incubator_slots"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_empty_slots,
        ),
    ),
)


SIMULATIONS = {
    "lab_incubation_end": (prepare, resolve),
    "format_incubation_duration": (direct_case, resolve_duration_format),
    "lookup_incubator_booking": (direct_case, resolve_booking_window),
    "get_incubation_start_date": (direct_case, resolve_start_date),
    "count_incubator_slots": (direct_case, resolve_empty_slots),
}
