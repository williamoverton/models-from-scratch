from decimal import Decimal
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
        start = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 24 * 60))
        end = start + timedelta(minutes=rng.randrange(1, 24 * 60 + 1))
        yield {
            "start": start.isoformat(timespec="minutes"),
            "end": end.isoformat(timespec="minutes"),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(start, end):
    minutes = int(
        (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        // 60
    )
    return f"Duration: {minutes} minutes."


def midnights_cases(rng, count):
    for case in cases(rng, count):
        end = datetime.fromisoformat(case["end"]) + timedelta(
            days=rng.choice((0, 0, 0, 1, 2, 3))
        )
        yield {
            "start_time": case["start"],
            "end_time": end.isoformat(timespec="minutes"),
        }


def resolve_midnights(start_time, end_time):
    start = datetime.fromisoformat(start_time).date()
    end = datetime.fromisoformat(end_time).date()
    return str((end - start).days)


def buffered_end_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "end_time": case["end"],
            "buffer_minutes": str(rng.choice((5, 10, 15, 20, 30, 45, 60, 90))),
        }


def resolve_buffered_end(end_time, buffer_minutes):
    end = datetime.fromisoformat(end_time) + timedelta(minutes=int(buffer_minutes))
    return end.isoformat(timespec="minutes")


def visit_charge_cases(rng, count):
    for _ in range(count):
        yield {
            "duration_minutes": str(rng.randrange(15, 181, 15)),
            "hourly_rate": str(rng.randrange(20, 91, 5)),
        }


def resolve_visit_charge(duration_minutes, hourly_rate):
    return f"${Decimal(duration_minutes) * Decimal(hourly_rate) / 60:.2f}"


def formatted_start_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "start_time": case["start"],
            "format_name": rng.choice(("clock only", "day-month-year and clock")),
        }


def resolve_formatted_start(start_time, format_name):
    timestamp = datetime.fromisoformat(start_time)
    pattern = "%H:%M" if format_name == "clock only" else "%d-%m-%Y %H:%M"
    return timestamp.strftime(pattern)


SCHEMA = Schema(
    id="schedule_duration_between_times",
    tools=(
        Tool(
            id="schedule_duration_between_times",
            names=(
                "calculate_appointment_duration",
                "elapsed_minutes",
                "compute_elapsed_minutes",
                "find_duration_between_timestamps",
                "get_appointment_length",
                "calculate_timestamp_difference",
                "measure_visit_duration",
                "compute_appointment_minutes",
                "find_elapsed_duration",
                "duration_in_minutes",
            ),
            descriptions=(
                "Calculate elapsed minutes between start and end.",
                "Find the duration between two timestamps.",
                "Compute the number of minutes from a start timestamp to an end timestamp.",
                "Determine an appointment length in minutes from its timestamps.",
                "Calculate elapsed whole minutes between same-timezone datetimes.",
                "Find the minute difference between an appointment start and end.",
                "Return the duration in minutes between the supplied date and time values.",
                "Measure elapsed time in minutes from the start to the end.",
                "Compute a visit duration using its start and end timestamps.",
                "Work out how many minutes separate two same-timezone timestamps.",
            ),
            parameters=(
                Parameter(names=("start", "start_time")),
                Parameter(names=("end", "end_time")),
            ),
        ),
        Tool(
            id="count_midnights_crossed",
            names=("count_midnights_crossed",),
            descriptions=("Count local date changes between two timestamps.",),
            parameters=(Parameter(("start_time",)), Parameter(("end_time",))),
        ),
        Tool(
            id="format_appointment_start",
            names=("format_appointment_start",),
            descriptions=("Format a start timestamp for display in a supplied style.",),
            parameters=(Parameter(("start_time",)), Parameter(("format_name",))),
        ),
        Tool(
            id="compute_buffered_visit_end",
            names=("compute_buffered_visit_end",),
            descriptions=(
                "Find a new end time by adding a buffer to an existing end.",
            ),
            parameters=(Parameter(("end_time",)), Parameter(("buffer_minutes",))),
        ),
        Tool(
            id="estimate_visit_charge",
            names=("estimate_visit_charge",),
            descriptions=(
                "Estimate the cost from a supplied duration and hourly rate.",
            ),
            parameters=(Parameter(("duration_minutes",)), Parameter(("hourly_rate",))),
        ),
    ),
    tasks=(
        Task(
            id="duration",
            traces=(
                (
                    User(
                        (
                            "An appointment starts at {start} and ends at {end}, in the same timezone. How many minutes long is it?",
                            "Calculate the duration in minutes from {start} to {end}; both timestamps use the same timezone.",
                            "How many minutes elapse between {start} and {end}, in the same timezone?",
                            "Find the appointment length in minutes, starting {start} and ending {end}; the timezone is shared.",
                            "Compute elapsed minutes from {start} through {end}, using the same timezone for both.",
                            "For timestamps {start} and {end} in one timezone, report the duration in minutes.",
                            "What is the minute difference between {start} and {end}? Both are in the same timezone.",
                            "Measure the visit from {start} to {end} in minutes; timestamps share a timezone.",
                            "Determine how many minutes the interval {start} to {end} lasts in the same timezone.",
                            "The start is {start} and the end is {end}, both in one timezone. Calculate elapsed minutes.",
                            "Give the duration in minutes for {start} until {end}, with no timezone difference.",
                            "Calculate the minutes between the same-timezone start {start} and end {end}.",
                        )
                    ),
                    Call("schedule_duration_between_times"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="midnights",
            traces=(
                (
                    User(
                        (
                            "A visit runs from {start_time} through {end_time} in the same local timezone. How many local date boundaries does it cross?",
                            "How many times does the calendar date change between {start_time} and {end_time}? Both timestamps use the same local timezone.",
                        )
                    ),
                    Call("count_midnights_crossed"),
                    Assistant(
                        (
                            "Local midnights crossed: {result}.",
                            "Number of date boundaries: {result}.",
                        )
                    ),
                ),
            ),
            cases=midnights_cases,
        ),
        Task(
            id="buffered_end",
            traces=(
                (
                    User(
                        (
                            "The visit ends at {end_time}; add {buffer_minutes} minutes to allow for cleanup. What’s the new local end timestamp?",
                            "Reserve a {buffer_minutes}-minute buffer after {end_time} and give the full timestamp when the buffer ends.",
                        )
                    ),
                    Call("compute_buffered_visit_end"),
                    Assistant(
                        ("Buffered end: {result}.", "Cleanup buffer ends at {result}.")
                    ),
                ),
            ),
            cases=buffered_end_cases,
        ),
        Task(
            id="visit_charge",
            traces=(
                (
                    User(
                        (
                            "What does a prorated {duration_minutes}-minute visit cost at {hourly_rate} dollars an hour?",
                            "The rate is {hourly_rate} dollars per hour. Estimate the fee for {duration_minutes} minutes with no minimum charge.",
                        )
                    ),
                    Call("estimate_visit_charge"),
                    Assistant(
                        (
                            "Visit charge: {result}.",
                            "At that rate the visit costs {result}.",
                        )
                    ),
                ),
            ),
            cases=visit_charge_cases,
        ),
        Task(
            id="formatted_start",
            traces=(
                (
                    User(
                        (
                            "Display appointment start {start_time} in the sample report style “{format_name}”. Keep the clock in 24-hour format.",
                            "Reformat the start timestamp {start_time} using the “{format_name}” style, with a 24-hour clock and hyphens between date parts when shown.",
                        )
                    ),
                    Call("format_appointment_start"),
                    Assistant(
                        ("Display text: {result}.", "Formatted start: {result}.")
                    ),
                ),
            ),
            cases=formatted_start_cases,
        ),
    ),
)


SIMULATIONS = {
    "schedule_duration_between_times": (prepare, resolve),
    "count_midnights_crossed": (direct_case, resolve_midnights),
    "compute_buffered_visit_end": (direct_case, resolve_buffered_end),
    "estimate_visit_charge": (direct_case, resolve_visit_charge),
    "format_appointment_start": (direct_case, resolve_formatted_start),
}
