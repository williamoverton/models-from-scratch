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
        opening = rng.randrange(7, 11) * 60
        closing = rng.randrange(16, 21) * 60
        time = rng.choice(
            (
                opening,
                closing,
                opening - 30,
                closing + 30,
                rng.randrange(opening, closing, 30),
            )
        )
        fmt = lambda t: f"{t // 60:02d}:{t % 60:02d}"
        yield {"opening": fmt(opening), "closing": fmt(closing), "time": fmt(time)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def _clock_text(minutes):
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}"


def _clock_minutes(time):
    hours, minutes = map(int, time.split(":"))
    return hours * 60 + minutes


def daily_minutes_cases(rng, count):
    for _ in range(count):
        opening = rng.randrange(7 * 60, 11 * 60, 15)
        closing = rng.randrange(15 * 60, 21 * 60, 15)
        yield {"opening": _clock_text(opening), "closing": _clock_text(closing)}


def resolve_daily_minutes(opening, closing):
    return str(_clock_minutes(closing) - _clock_minutes(opening))


def staff_break_cases(rng, count):
    for _ in range(count):
        start = rng.randrange(10 * 60, 15 * 60, 15)
        end = start + rng.randrange(15, 61, 15)
        time = rng.choice((start, end, start - 5, end + 5, rng.randrange(start, end)))
        yield {
            "break_start": _clock_text(start),
            "break_end": _clock_text(end),
            "time": _clock_text(time),
        }


def resolve_staff_break(time, break_start, break_end):
    return "yes" if break_start <= time < break_end else "no"


def sign_cases(rng, count):
    for case in daily_minutes_cases(rng, count):
        yield {**case, "time_format": rng.choice(("12-hour", "24-hour"))}


def resolve_sign(opening, closing, time_format):
    def display(time):
        if time_format == "24-hour":
            return time
        hour, minute = map(int, time.split(":"))
        suffix = "AM" if hour < 12 else "PM"
        return f"{hour % 12 or 12}:{minute:02d} {suffix}"

    return f"Open {display(opening)}–{display(closing)}"


_HOLIDAY_HOURS = {
    "Aster": (
        ("2026-07-04", "10:00–14:00"),
        ("2026-09-07", "09:00–13:00"),
        ("2026-12-25", "closed"),
    ),
    "Birch": (
        ("2026-07-04", "closed"),
        ("2026-09-07", "10:00–16:00"),
        ("2026-12-25", "11:00–14:00"),
    ),
    "Cedar": (
        ("2026-07-04", "09:30–12:30"),
        ("2026-09-07", "closed"),
        ("2026-12-25", "closed"),
    ),
}


def holiday_cases(rng, count):
    for _ in range(count):
        day = date(2026, 6, 1) + timedelta(days=rng.randrange(207))
        yield {
            "location_id": rng.choice(tuple(_HOLIDAY_HOURS)),
            "reference_date": day.isoformat(),
        }


def resolve_holiday(location_id, reference_date):
    day, hours = next(
        entry for entry in _HOLIDAY_HOURS[location_id] if entry[0] > reference_date
    )
    return f"{day}, {hours}"


SCHEMA = Schema(
    id="schedule_opening_check",
    tools=(
        Tool(
            id="schedule_opening_check",
            names=(
                "check_opening_hours",
                "is_time_open",
                "check_time_within_hours",
                "determine_business_hours_status",
                "compare_time_to_opening_hours",
                "check_daily_hours",
                "evaluate_open_time",
                "find_hours_membership",
                "check_business_time",
                "assess_time_against_hours",
            ),
            descriptions=(
                "Check a time against inclusive opening and exclusive closing times.",
                "Determine whether a time falls within business hours, including opening but excluding closing.",
                "Test whether a time is at or after opening and before closing.",
                "Check if a clock time lies in the half-open interval of business hours.",
                "Classify a time as within or outside the given opening and closing times.",
                "Determine whether a time is in the interval from opening inclusive to closing exclusive.",
                "Compare a time with business hours, counting opening but not closing.",
                "Report whether the specified time falls within the half-open hours.",
                "Evaluate a time against an inclusive opening and exclusive closing boundary.",
                "Check daily hours for a time, excluding the closing instant.",
            ),
            parameters=(
                Parameter(names=("time", "check_time")),
                Parameter(names=("opening", "opens_at")),
                Parameter(names=("closing", "closes_at")),
            ),
        ),
        Tool(
            id="calculate_daily_open_minutes",
            names=("calculate_daily_open_minutes",),
            descriptions=("Measure the total length of a business day in minutes.",),
            parameters=(Parameter(("opening",)), Parameter(("closing",))),
        ),
        Tool(
            id="get_next_holiday_hours",
            names=("get_next_holiday_hours",),
            descriptions=("List special opening hours for the next holiday.",),
            parameters=(Parameter(("location_id",)), Parameter(("reference_date",))),
        ),
        Tool(
            id="check_staff_break_window",
            names=("check_staff_break_window",),
            descriptions=("Check whether a time is inside a staff break interval.",),
            parameters=(
                Parameter(("time",)),
                Parameter(("break_start",)),
                Parameter(("break_end",)),
            ),
        ),
        Tool(
            id="format_daily_hours_sign",
            names=("format_daily_hours_sign",),
            descriptions=("Format opening and closing times for a storefront sign.",),
            parameters=(
                Parameter(("opening",)),
                Parameter(("closing",)),
                Parameter(("time_format",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="check",
            traces=(
                (
                    User(
                        (
                            "Hours are {opening} to {closing}, opening inclusive and closing exclusive. Is {time} within hours?",
                            "Does {time} fall in [{opening}, {closing})? Opening counts, closing does not.",
                            "Check whether {time} is at or after {opening} and strictly before {closing}.",
                            "Is {time} open if hours start at {opening} inclusive and end at {closing} exclusive?",
                            "Compare {time} to hours {opening}–{closing}: include opening, exclude closing.",
                            "Determine if {time} is within [{opening}, {closing}).",
                            "For opening {opening} and closing {closing}, is {time} in hours? Count opening but not closing.",
                            "Check {time} against {opening} through {closing}, including only the opening boundary.",
                            "Is {time} at least {opening} and less than {closing}?",
                            "Does {time} qualify under hours from {opening} inclusive to {closing} exclusive?",
                            "Classify {time} as within or outside {opening}–{closing}; opening counts and closing does not.",
                            "Given the half-open hours [{opening}, {closing}), check {time}.",
                        )
                    ),
                    Call("schedule_opening_check"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="daily_minutes",
            traces=(
                (
                    User(
                        (
                            "The shop opens at {opening} and closes at {closing} that same day. For how many minutes is it open?",
                            "Give the length of the opening window in minutes, from {opening} to {closing} on one day.",
                        )
                    ),
                    Call("calculate_daily_open_minutes"),
                    Assistant(
                        (
                            "Open for {result} minutes.",
                            "The shop is open for {result} minutes in total.",
                        )
                    ),
                ),
            ),
            cases=daily_minutes_cases,
        ),
        Task(
            id="staff_break",
            traces=(
                (
                    User(
                        (
                            "Does {time} fall during the staff break from {break_start} to {break_end}? Include the start but not the end.",
                            "The break starts at {break_start}, and staff return at {break_end}. Are they on break at {time}?",
                        )
                    ),
                    Call("check_staff_break_window"),
                    Assistant(
                        ("On break: {result}.", "Is that within the break? {result}.")
                    ),
                ),
            ),
            cases=staff_break_cases,
        ),
        Task(
            id="sign",
            traces=(
                (
                    User(
                        (
                            "Print the shop’s hours on a sign in {time_format} notation. The hours are {opening} to {closing}.",
                            "Make a one-line {time_format} storefront sign for doors opening at {opening} and closing at {closing}.",
                        )
                    ),
                    Call("format_daily_hours_sign"),
                    Assistant(("Sign: {result}", "Here is the sign text: {result}")),
                ),
            ),
            cases=sign_cases,
        ),
        Task(
            id="holiday",
            traces=(
                (
                    User(
                        (
                            "What holiday hours does the sample shop at {location_id} list for the first holiday after {reference_date}?",
                            "For {location_id}, find the next holiday strictly after {reference_date} and show its schedule from the sample calendar.",
                        )
                    ),
                    Call("get_next_holiday_hours"),
                    Assistant(
                        (
                            "Next holiday schedule: {result}.",
                            "The published holiday schedule is {result}.",
                        )
                    ),
                ),
            ),
            cases=holiday_cases,
        ),
    ),
)


def resolve(time, opening, closing):
    status = "within" if opening <= time < closing else "outside"
    return f"{time} is {status} the hours {opening}–{closing}."


SIMULATIONS = {
    "schedule_opening_check": (prepare, resolve),
    "calculate_daily_open_minutes": (direct_case, resolve_daily_minutes),
    "check_staff_break_window": (direct_case, resolve_staff_break),
    "format_daily_hours_sign": (direct_case, resolve_sign),
    "get_next_holiday_hours": (direct_case, resolve_holiday),
}
