from datetime import date as Date, timedelta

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
        day = Date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {"date": day.isoformat()}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"date": case["date"]})


_DAILY_RECORDS = {
    "2026-07-10": (("08:30", "14:30"), 1),
    "2026-07-11": (("09:30", "11:30", "14:30"), 0),
    "2026-07-12": ((), 3),
    "2026-07-13": (("13:30",), 2),
    "2026-07-14": (("10:30", "13:30"), 1),
    "2026-07-15": (("08:30", "11:30", "16:30"), 4),
    "2026-07-16": (("09:30", "11:30"), 0),
}


def day_record_cases(rng, count):
    for _ in range(count):
        yield {"date": rng.choice(tuple(_DAILY_RECORDS))}


def resolve_reserved(date):
    return ", ".join(_DAILY_RECORDS[date][0]) or "none"


def resolve_cancellations(date):
    return str(_DAILY_RECORDS[date][1])


def resolve_template(date):
    weekday = Date.fromisoformat(date).weekday()
    return ("standard weekday", "short Saturday", "Sunday skeleton shift")[
        max(weekday - 4, 0)
    ]


_DAILY_STAFF = {
    "2026-07-10": ("Avery", "Blair"),
    "2026-07-11": ("Chen",),
    "2026-07-12": ("Dev",),
    "2026-07-13": ("Emi", "Fran"),
    "2026-07-14": ("Avery", "Chen", "Fran"),
    "2026-07-15": ("Blair", "Emi"),
    "2026-07-16": ("Avery", "Dev"),
}


def resolve_staff(date):
    return ", ".join(_DAILY_STAFF[date])


SCHEMA = Schema(
    id="schedule_list_by_date",
    tools=(
        Tool(
            id="schedule_list_by_date",
            names=(
                "list_date_slots",
                "show_day_availability",
                "get_appointment_slots_by_date",
                "find_daily_open_slots",
                "list_available_times",
                "get_day_appointment_times",
                "lookup_date_availability",
                "show_available_appointments",
                "retrieve_daily_slots",
                "find_appointments_on_date",
            ),
            descriptions=(
                "Look up available appointment times for a date.",
                "List open slots on a specified day.",
                "Return the available appointment times for the given date.",
                "Find open appointment slots on a particular day.",
                "Show the scheduled availability for a specified date.",
                "Retrieve the available time slots for one calendar date.",
                "List appointment times available on the requested day.",
                "Look up a day's open appointment times.",
                "Provide the available slots for an ISO calendar date.",
                "Display appointment availability for the supplied date.",
            ),
            parameters=(Parameter(names=("date", "day")),),
        ),
        Tool(
            id="list_reserved_day_slots",
            names=("list_reserved_day_slots",),
            descriptions=("Look up times already reserved on a calendar date.",),
            parameters=(Parameter(("date",)),),
        ),
        Tool(
            id="get_daily_cancellation_count",
            names=("get_daily_cancellation_count",),
            descriptions=("Count appointment cancellations on the given day.",),
            parameters=(Parameter(("date",)),),
        ),
        Tool(
            id="get_date_schedule_template",
            names=("get_date_schedule_template",),
            descriptions=("Return the regular schedule template assigned to a date.",),
            parameters=(Parameter(("date",)),),
        ),
        Tool(
            id="list_day_staff_assignments",
            names=("list_day_staff_assignments",),
            descriptions=("List staff assigned to work on the specified date.",),
            parameters=(Parameter(("date",)),),
        ),
    ),
    tasks=(
        Task(
            id="list",
            traces=(
                (
                    User(
                        (
                            "What appointment slots are available on {date}?",
                            "List the open appointment times for {date}.",
                            "Show me the available slots on {date}.",
                            "Find appointment availability for {date}.",
                            "Which times can I book on {date}?",
                            "Retrieve the open slots for {date}.",
                            "Give me the appointment times available on {date}.",
                            "Check the schedule for open appointments on {date}.",
                            "Show the bookable times for {date}.",
                            "What openings are there on {date}?",
                            "Please look up available appointments for {date}.",
                            "Display the slots available on the date {date}.",
                        )
                    ),
                    Call("schedule_list_by_date"),
                    Assistant(("{result}", "Here are the slots: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="reserved",
            traces=(
                (
                    User(
                        (
                            "On {date}, which appointment times in the sample calendar are already reserved? Leave out the openings.",
                            "Look up the slots already taken on {date}. Do not include any available times.",
                        )
                    ),
                    Call("list_reserved_day_slots"),
                    Assistant(
                        ("Reserved times: {result}.", "Slots already booked: {result}.")
                    ),
                ),
            ),
            cases=day_record_cases,
        ),
        Task(
            id="cancellations",
            traces=(
                (
                    User(
                        (
                            "How many cancellations did the sample calendar record on {date}?",
                            "Give only the total number of appointments canceled on {date} in the sample records.",
                        )
                    ),
                    Call("get_daily_cancellation_count"),
                    Assistant(
                        (
                            "Cancellations: {result}.",
                            "The calendar logged {result} cancellations.",
                        )
                    ),
                ),
            ),
            cases=day_record_cases,
        ),
        Task(
            id="template",
            traces=(
                (
                    User(
                        (
                            "Which regular schedule template is assigned to {date} in the sample calendar?",
                            "For {date}, give the calendar’s template name, not the individual appointment slots.",
                        )
                    ),
                    Call("get_date_schedule_template"),
                    Assistant(
                        (
                            "Assigned template: {result}.",
                            "The calendar uses the {result} template.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="staff",
            traces=(
                (
                    User(
                        (
                            "Who is assigned to work on {date} in the sample staffing rota?",
                            "List the people on duty on {date}, using the fictional calendar’s staff assignments.",
                        )
                    ),
                    Call("list_day_staff_assignments"),
                    Assistant(("On duty: {result}.", "The roster assigns {result}.")),
                ),
            ),
            cases=day_record_cases,
        ),
    ),
)


def resolve(date):
    day = Date.fromisoformat(date)
    first = 8 + day.toordinal() % 3
    slots = ", ".join(f"{hour:02d}:00" for hour in (first, first + 3, first + 6))
    return f"Available slots on {date}: {slots}."


SIMULATIONS = {
    "schedule_list_by_date": (prepare, resolve),
    "list_reserved_day_slots": (direct_case, resolve_reserved),
    "get_daily_cancellation_count": (direct_case, resolve_cancellations),
    "get_date_schedule_template": (direct_case, resolve_template),
    "list_day_staff_assignments": (direct_case, resolve_staff),
}
