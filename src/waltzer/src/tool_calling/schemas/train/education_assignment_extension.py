from datetime import date, timedelta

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
        due = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {"due_date": due.isoformat(), "days": str(rng.randint(1, 14))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(due_date, days):
    return (date.fromisoformat(due_date) + timedelta(days=int(days))).isoformat()


LATE_POLICIES = {
    "ART-112": "Up to two calendar days late with no penalty",
    "MAT-205": "Ten percentage points off per day, up to three days",
    "HIS-304": "Late work requires a prior written extension",
}


def weekday_cases(rng, count):
    for case in cases(rng, count):
        yield {"due_date": case["due_date"]}


def extension_hour_cases(rng, count):
    for case in cases(rng, count):
        yield {"days": case["days"]}


def late_policy_cases(rng, count):
    for _ in range(count):
        yield {"course_id": rng.choice(tuple(LATE_POLICIES))}


def reminder_cases(rng, count):
    for _ in range(count):
        assignment = rng.choice(
            ("Sketch Portfolio", "Reading Journal", "Map Quiz", "Field Report")
        )
        due_date = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {"assignment": assignment, "due_date": due_date.isoformat()}


def resolve_get_due_date_weekday(due_date):
    weekdays = (
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    )
    return weekdays[date.fromisoformat(due_date).weekday()]


def resolve_count_extension_hours(days):
    return str(24 * int(days))


def resolve_read_late_submission_policy(course_id):
    return LATE_POLICIES[course_id]


def resolve_format_deadline_reminder(due_date, assignment):
    return (
        f"Reminder: {assignment} is due on {date.fromisoformat(due_date).isoformat()}."
    )


SCHEMA = Schema(
    id="education_assignment_extension",
    tools=(
        Tool(
            id="education_assignment_extension",
            names=(
                "calculate_extended_due_date",
                "extend_assignment_deadline",
                "compute_extended_due_date",
                "calculate_assignment_extension",
                "add_deadline_days",
                "compute_new_due_date",
                "calculate_deadline_extension",
                "add_calendar_days_to_due_date",
                "get_extended_deadline",
                "find_extended_due_date",
            ),
            descriptions=(
                "Add calendar days to an assignment due date.",
                "Calculate the extended deadline using calendar days.",
                "Compute the due date by adding calendar days.",
                "Calculate an assignment deadline extended by calendar days.",
                "Add the specified calendar days to the due date.",
                "Compute the new due date from the original and calendar days.",
                "Calculate a deadline extension in calendar days.",
                "Add calendar days to an assignment’s original due date.",
                "Get the extended deadline by adding calendar days.",
                "Find the new due date after a calendar-day extension.",
            ),
            parameters=(
                Parameter(names=("due_date", "original_due_date")),
                Parameter(names=("days", "extension_days")),
            ),
        ),
        Tool(
            id="get_due_date_weekday",
            names=("get_due_date_weekday",),
            descriptions=("Return the weekday of the original deadline.",),
            parameters=(Parameter(("due_date",)),),
        ),
        Tool(
            id="count_extension_hours",
            names=("count_extension_hours",),
            descriptions=("Express a calendar-day extension in hours.",),
            parameters=(Parameter(("days",)),),
        ),
        Tool(
            id="read_late_submission_policy",
            names=("read_late_submission_policy",),
            descriptions=("Look up the course late-work rules.",),
            parameters=(Parameter(("course_id",)),),
        ),
        Tool(
            id="format_deadline_reminder",
            names=("format_deadline_reminder",),
            descriptions=("Draft reminder text for the supplied due date.",),
            parameters=(
                Parameter(("due_date",)),
                Parameter(("assignment",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="extension",
            traces=(
                (
                    User(
                        (
                            "An assignment is due {due_date}; extend it by {days} calendar days. What is the new due date?",
                            "Move the assignment deadline from {due_date} forward by {days} calendar days. What date results?",
                            "What is the extended due date if {days} calendar days are added to {due_date}?",
                            "The original assignment deadline is {due_date}. Add {days} calendar days to find its new due date.",
                            "Extend a due date of {due_date} by {days} calendar days and report the new deadline.",
                            "An assignment has a {days}-calendar-day extension on its {due_date} due date. When is it due now?",
                            "Calculate the new assignment due date: original {due_date}, extension {days} calendar days.",
                            "Starting from {due_date}, advance the assignment deadline {days} calendar days. What is the revised date?",
                            "The deadline {due_date} has been extended by {days} calendar days. Find the updated due date.",
                            "Add {days} calendar days to the assignment's original due date of {due_date}. What is the result?",
                            "If an assignment due {due_date} gets {days} more calendar days, what is its new due date?",
                        )
                    ),
                    Call("education_assignment_extension"),
                    Assistant(("The new due date is {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="weekday",
            traces=(
                (
                    User(
                        (
                            "The original deadline was {due_date}. On what day of the week was it due?",
                            "Before any extension, the assignment was due on {due_date}. Name that weekday.",
                        )
                    ),
                    Call("get_due_date_weekday"),
                    Assistant(("The original deadline fell on {result}.",)),
                ),
            ),
            cases=weekday_cases,
        ),
        Task(
            id="hours",
            traces=(
                (
                    User(
                        (
                            "Express this {days}-day extension in hours using 24 hours per day.",
                            "How many hours does an extension of {days} full days give?",
                        )
                    ),
                    Call("count_extension_hours"),
                    Assistant(("The extension is {result} hours.",)),
                ),
            ),
            cases=extension_hour_cases,
        ),
        Task(
            id="late_policy",
            traces=(
                (
                    User(
                        (
                            "What does sample course {course_id} allow for late submissions?",
                            "Find the late-work rule in the sample syllabus for {course_id}.",
                        )
                    ),
                    Call("read_late_submission_policy"),
                    Assistant(("The sample syllabus says: {result}.",)),
                ),
            ),
            cases=late_policy_cases,
        ),
        Task(
            id="reminder",
            traces=(
                (
                    User(
                        (
                            "Draft a one-line reminder that {assignment} is due {due_date}.",
                            "Write a short deadline reminder for {assignment}, using the due date {due_date}.",
                        )
                    ),
                    Call("format_deadline_reminder"),
                    Assistant(("Draft: {result}",)),
                ),
            ),
            cases=reminder_cases,
        ),
    ),
)


SIMULATIONS = {
    "education_assignment_extension": (prepare, resolve),
    "get_due_date_weekday": (direct_case, resolve_get_due_date_weekday),
    "count_extension_hours": (direct_case, resolve_count_extension_hours),
    "read_late_submission_policy": (direct_case, resolve_read_late_submission_policy),
    "format_deadline_reminder": (direct_case, resolve_format_deadline_reminder),
}
