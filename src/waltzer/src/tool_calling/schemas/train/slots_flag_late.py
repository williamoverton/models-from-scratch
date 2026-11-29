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
        cutoff = rng.randrange(11, 16) * 60
        times = rng.sample(range(cutoff - 180, cutoff + 1, 30), 2) + [
            cutoff + rng.randrange(1, 7) * 30
        ]
        names = rng.sample(("Avery", "Blair", "Casey", "Devon", "Emery", "Frankie"), 3)
        entries = list(zip(names, times))
        rng.shuffle(entries)
        yield {
            "cutoff": f"{cutoff // 60:02d}:{cutoff % 60:02d}",
            "appointments": "; ".join(
                f"{name} {t // 60:02d}:{t % 60:02d}" for name, t in entries
            ),
        }


def prepare(*, task_id, case):
    name, _ = next(
        item.split()
        for item in case["appointments"].split("; ")
        if item.split()[1] > case["cutoff"]
    )
    return Decision(fields=case, arguments={"appointment": name})


_CHECK_INS = {
    "Avery": ("14:30", "14:24"),
    "Blair": ("09:00", "09:09"),
    "Casey": ("11:45", "11:45"),
    "Devon": ("15:15", "15:28"),
    "Emery": ("10:30", "10:27"),
    "Frankie": ("12:00", "12:04"),
}


def arrival_cases(rng, count):
    for _ in range(count):
        name = rng.choice(tuple(_CHECK_INS))
        yield {"appointment_name": name, "scheduled": _CHECK_INS[name][0]}


def prepare_arrival(*, task_id, case):
    return Decision(
        fields=case, arguments={"appointment_name": case["appointment_name"]}
    )


def resolve_arrival(appointment_name):
    return _CHECK_INS[appointment_name][1]


def rollover_cases(rng, count):
    for _ in range(count):
        day = Date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {"date": day.isoformat()}


def resolve_rollover(date):
    return (Date.fromisoformat(date) + timedelta(days=1)).isoformat()


def late_notice_cases(rng, count):
    for _ in range(count):
        yield {
            "appointment_name": rng.choice(tuple(_CHECK_INS)),
            "delay_minutes": str(rng.randrange(5, 51, 5)),
        }


def resolve_late_notice(appointment_name, delay_minutes):
    return f"Hi {appointment_name}, we are running {delay_minutes} minutes behind schedule. Thanks for your patience."


_SAMPLE_CALENDARS = {
    "CAL-Aster": {"Avery": "09:30", "Blair": None, "Casey": "14:30"},
    "CAL-Birch": {"Devon": None, "Emery": None, "Frankie": "10:00"},
    "CAL-Cedar": {"Avery": "13:00", "Casey": "14:00", "Emery": "15:00"},
    "CAL-Meadow": {"Blair": "10:30", "Frankie": None},
}


def missing_start_cases(rng, count):
    for _ in range(count):
        yield {"calendar_id": rng.choice(tuple(_SAMPLE_CALENDARS))}


def resolve_missing_start(calendar_id):
    return (
        ", ".join(
            name
            for name, start in _SAMPLE_CALENDARS[calendar_id].items()
            if start is None
        )
        or "none"
    )


SCHEMA = Schema(
    id="schedule_flag_after_cutoff",
    tools=(
        Tool(
            id="schedule_flag_after_cutoff",
            names=(
                "flag_late_appointment",
                "mark_after_cutoff",
                "flag_named_appointment",
                "record_appointment_flag",
                "acknowledge_flagged_appointment",
                "mark_named_appointment",
                "report_flagged_visit",
                "submit_appointment_for_review",
                "flag_selected_visit",
                "identify_appointment_for_review",
            ),
            descriptions=(
                "Acknowledge the appointment selected for flagging.",
                "Mark a specified appointment for review.",
                "Flag the supplied appointment name.",
                "Return an acknowledgement for the named appointment flag.",
                "Record the specified appointment as flagged.",
                "Identify the named appointment selected for review.",
                "Mark the provided appointment name for flagging.",
                "Report the appointment supplied for review.",
                "Acknowledge the selected appointment by name.",
                "Return the named appointment as flagged.",
            ),
            parameters=(Parameter(names=("appointment", "name")),),
        ),
        Tool(
            id="get_appointment_arrival_time",
            names=("get_appointment_arrival_time",),
            descriptions=("Return a visitor's recorded check-in time.",),
            parameters=(Parameter(("appointment_name",)),),
        ),
        Tool(
            id="get_next_day_rollover",
            names=("get_next_day_rollover",),
            descriptions=(
                "Return the next calendar date for an after-hours schedule.",
            ),
            parameters=(Parameter(("date",)),),
        ),
        Tool(
            id="list_appointments_missing_start",
            names=("list_appointments_missing_start",),
            descriptions=("List appointments without a recorded start time.",),
            parameters=(Parameter(("calendar_id",)),),
        ),
        Tool(
            id="preview_late_notice",
            names=("preview_late_notice",),
            descriptions=("Render an unsent notice for a delayed appointment.",),
            parameters=(
                Parameter(("appointment_name",)),
                Parameter(("delay_minutes",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Appointments: {appointments}. Flag the one starting strictly after {cutoff}.",
                            "Which appointment in {appointments} starts later than {cutoff}? Flag it; a start exactly at the cutoff does not qualify.",
                            "Flag the appointment in {appointments} whose start exceeds {cutoff}; equality does not count.",
                            "From {appointments}, flag the visit strictly later than {cutoff}.",
                            "Identify and flag the appointment starting after, not at, {cutoff}: {appointments}.",
                            "Review {appointments} and flag the one with a start time greater than {cutoff}.",
                            "Which entry in {appointments} begins strictly after {cutoff}? Flag it.",
                            "Flag the named appointment beyond the {cutoff} cutoff in {appointments}; exclude equal times.",
                            "In {appointments}, mark the appointment whose start is later than {cutoff}, not equal.",
                            "Find the appointment in {appointments} that starts strictly subsequent to {cutoff}, and flag it.",
                            "Please flag the visit starting after {cutoff} among {appointments}; the boundary is excluded.",
                            "Among {appointments}, flag the one that begins strictly past {cutoff}.",
                        )
                    ),
                    Call("schedule_flag_after_cutoff"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="arrival",
            traces=(
                (
                    User(
                        (
                            "{appointment_name} was scheduled for {scheduled}. What time did they actually check in according to the sample log?",
                            "Look up {appointment_name}’s recorded arrival for the sample appointment scheduled at {scheduled}.",
                        )
                    ),
                    Call("get_appointment_arrival_time"),
                    Assistant(
                        (
                            "Actual check-in: {result}.",
                            "The visitor checked in at {result}.",
                        )
                    ),
                ),
            ),
            cases=arrival_cases,
        ),
        Task(
            id="rollover",
            traces=(
                (
                    User(
                        (
                            "The after-hours schedule for {date} rolls over at midnight. What calendar date starts then?",
                            "What date immediately follows {date} on the appointment calendar?",
                        )
                    ),
                    Call("get_next_day_rollover"),
                    Assistant(
                        (
                            "Next calendar date: {result}.",
                            "The schedule rolls over to {result}.",
                        )
                    ),
                ),
            ),
            cases=rollover_cases,
        ),
        Task(
            id="late_notice",
            traces=(
                (
                    User(
                        (
                            "Please draft a note to {appointment_name} that we are running {delay_minutes} minutes late. Don’t send it.",
                            "Show an unsent message letting {appointment_name} know their appointment is delayed by {delay_minutes} minutes.",
                        )
                    ),
                    Call("preview_late_notice"),
                    Assistant(
                        ("Draft: {result}", "Here is the unsent wording: {result}")
                    ),
                ),
            ),
            cases=late_notice_cases,
        ),
        Task(
            id="missing_start",
            traces=(
                (
                    User(
                        (
                            "Which appointments in sample calendar {calendar_id} have no start time recorded?",
                            "Find the appointments with blank starts in {calendar_id}. I’m auditing the fictional schedule, not looking for late arrivals.",
                        )
                    ),
                    Call("list_appointments_missing_start"),
                    Assistant(
                        (
                            "Missing a start time: {result}.",
                            "Appointments without a recorded start: {result}.",
                        )
                    ),
                ),
            ),
            cases=missing_start_cases,
        ),
    ),
)


def resolve(appointment):
    return f"Flagged {appointment}."


SIMULATIONS = {
    "schedule_flag_after_cutoff": (prepare, resolve),
    "get_appointment_arrival_time": (prepare_arrival, resolve_arrival),
    "get_next_day_rollover": (direct_case, resolve_rollover),
    "preview_late_notice": (direct_case, resolve_late_notice),
    "list_appointments_missing_start": (direct_case, resolve_missing_start),
}
