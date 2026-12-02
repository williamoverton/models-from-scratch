from datetime import date, timedelta
from hashlib import blake2s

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


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
ROUTINES = (
    "water patio plants",
    "check the meter",
    "sort receipts",
    "back up photos",
    "take out recycling",
)
TIMES = ("07:30", "17:00", "18:15", "20:00")
EPOCH = date(2027, 1, 4)


def _rule(series):
    routine_seed, day_seed, time_seed = blake2s(series.encode(), digest_size=3).digest()
    return {
        "routine": ROUTINES[routine_seed % len(ROUTINES)],
        "day": DAYS[day_seed % len(DAYS)],
        "time": TIMES[time_seed % len(TIMES)],
    }


def _journal(series, day):
    calendar_day = date.fromisoformat(day)
    override_seed = blake2s(f"{series}/{day}".encode(), digest_size=1).digest()[0]
    if DAYS[calendar_day.weekday()] == _rule(series)["day"] and override_seed % 4 == 0:
        hour = 12 + override_seed // 4 % 4
        return {
            "state": "moved",
            "note": f"Manual exception: shifted to {hour:02d}:45.",
            "time": f"{hour:02d}:45",
        }
    return {"state": "none", "note": "No manual exception on that date."}


def _occurrence(series, day):
    rule = _rule(series)
    if DAYS[date.fromisoformat(day).weekday()] != rule["day"]:
        return {"state": "not scheduled", "series_day": rule["day"]}
    journal = _journal(series, day)
    return {
        "state": "scheduled",
        "series_day": rule["day"],
        "time": journal.get("time", rule["time"]),
        "occurrence": f"{series}/{day}",
    }


def _set_occurrence(occurrence, time):
    series, day = occurrence.split("/", 1)
    current = _occurrence(series, day)
    if current["state"] != "scheduled":
        return f"No occurrence to update on {day}."
    return f"Moved {series} on {day} to {time} only; the weekly rule is unchanged."


def _set_series(series, weekday, time):
    return f"Changed {series} ({_rule(series)['routine']}) to every {weekday} at {time}. Date-specific exceptions stay in place."


def _sample(rng, count, *, scheduled):
    for _ in range(count):
        series = f"R-{rng.randrange(1000, 10000)}"
        rule_day = DAYS.index(_rule(series)["day"])
        day_offset = 0 if scheduled else rng.randrange(1, len(DAYS))
        day = EPOCH + timedelta(
            weeks=rng.randrange(1, 47), days=(rule_day + day_offset) % len(DAYS)
        )
        yield {
            "series": series,
            "day": day.isoformat(),
            "new_time": rng.choice(("08:45", "10:30", "14:20", "19:05", "21:15")),
            "new_day": DAYS[(rule_day + rng.randrange(1, len(DAYS))) % len(DAYS)],
        }


def _scheduled(rng, count):
    return _sample(rng, count, scheduled=True)


def _off_day(rng, count):
    return _sample(rng, count, scheduled=False)


SERIES = Parameter(("series", "recurrence_id"))
DATE = Parameter(("day", "on_date"))
TIME = Parameter(("time", "local_time"))
ONE_DATE = User(
    (
        "If {series} has an occurrence on {day}, move just that one to {new_time} local time.",
        "For {series}, reschedule {day} alone to {new_time}, assuming it's on the calendar.",
        "Change the {day} instance of {series} to {new_time} if it exists; leave the repeat rule alone.",
    )
)
READ_DATE = Call("occurrence", save_as="instance", series="{series}", day="{day}")

SCHEMA = Schema(
    id="personal_recurring_task_exception",
    offer_all_tools=True,
    tools=(
        Tool(
            "rule",
            ("read_weekly_rule", "lookup_task_series"),
            (
                "Read the default weekday and time for a repeating task.",
                "Show recurrence defaults, excluding date overrides.",
            ),
            (SERIES,),
        ),
        Tool(
            "occurrence",
            ("read_calendar_instance", "find_task_on_date"),
            (
                "Find a scheduled instance and its effective time on a date.",
                "Look up a single occurrence and return its reference if present.",
            ),
            (SERIES, DATE),
        ),
        Tool(
            "journal",
            ("read_override_log", "lookup_date_exception"),
            (
                "Read the manual exception recorded for a particular date.",
                "Check whether a one-off change is in the schedule journal.",
            ),
            (SERIES, DATE),
        ),
        Tool(
            "set_occurrence",
            ("move_task_instance", "reschedule_one_date"),
            (
                "Change the time for one identified occurrence, not the rule.",
                "Set a date-specific time using the occurrence reference.",
            ),
            (Parameter(("occurrence", "instance_ref")), TIME),
        ),
        Tool(
            "set_series",
            ("change_weekly_rule", "reschedule_whole_series"),
            (
                "Replace the recurring weekday and time; retain existing date overrides.",
                "Update the series defaults, rather than a particular instance.",
            ),
            (SERIES, Parameter(("weekday", "repeat_day")), TIME),
        ),
    ),
    tasks=(
        Task(
            "read_default",
            (
                (
                    User(
                        (
                            "When does {series} normally repeat? Ignore exceptions.",
                            "What weekday and time are set on the recurring rule for {series}?",
                            "Read the default schedule for {series}, not what's on any one date.",
                        )
                    ),
                    Call("rule", series="{series}"),
                    Assistant(
                        (
                            "The default for {result.routine} is every {result.day} at {result.time}.",
                        )
                    ),
                ),
            ),
            _scheduled,
        ),
        Task(
            "check_date",
            (
                (
                    User(
                        (
                            "What time is {series} actually set for on {day}? Just check.",
                            "Look up the time on the calendar for {series} on {day}; no changes.",
                            "For {series} on {day}, tell me the time I'd see on the schedule.",
                        )
                    ),
                    READ_DATE,
                    Assistant(("{series} is scheduled at {instance.time} on {day}.",)),
                ),
            ),
            _scheduled,
        ),
        Task(
            "review_override",
            (
                (
                    User(
                        (
                            "Did anyone manually override {series} on {day}? Check the change log.",
                            "On {day}, I only want the saved exception for {series}, if there is one.",
                            "Read the override journal for {series} on {day}; don't move anything.",
                        )
                    ),
                    Call("journal", series="{series}", day="{day}"),
                    Assistant(("{result.note} Nothing changed.",)),
                ),
            ),
            _scheduled,
        ),
        Task(
            "compare_rule_and_override",
            (
                (
                    User(
                        (
                            "For {series} on {day}, compare the weekly default with the override log.",
                            "Is there a recorded exception to the normal time for {series} on {day}? Check both records.",
                            "What's the repeating time for {series}, and does the journal override it on {day}?",
                        )
                    ),
                    Call("rule", save_as="rule", series="{series}"),
                    Call("journal", series="{series}", day="{day}"),
                    Assistant(
                        (
                            "The weekly rule is {rule.day} at {rule.time}. For {day}: {result.note}",
                        )
                    ),
                ),
            ),
            _scheduled,
        ),
        Task(
            "change_date_a",
            (
                (
                    ONE_DATE,
                    READ_DATE,
                    Call(
                        "set_occurrence",
                        occurrence="{instance.occurrence}",
                        time="{new_time}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _scheduled,
        ),
        Task(
            "change_date_b",
            (
                (
                    ONE_DATE,
                    READ_DATE,
                    Assistant(
                        (
                            "{series} has no occurrence on {day}; it repeats on {instance.series_day}. I left it alone.",
                        )
                    ),
                ),
            ),
            _off_day,
        ),
        Task(
            "rewrite_rule",
            (
                (
                    User(
                        (
                            "Change the whole {series} schedule to every {new_day} at {new_time}, not just one week.",
                            "Set {series} to repeat on {new_day} at {new_time} from now on; keep existing date overrides.",
                            "For the recurring defaults on {series}, make the weekday {new_day} and the local time {new_time}.",
                        )
                    ),
                    Call(
                        "set_series",
                        series="{series}",
                        weekday="{new_day}",
                        time="{new_time}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _scheduled,
        ),
        Task(
            "clarify_scope",
            (
                (
                    User(
                        (
                            "Move {series} to {new_time}. I haven't decided if this is for one day or every week.",
                            "I'd like {series} at {new_time}; can we check the routine before changing any dates?",
                            "Can you move {series} to {new_time}? I don't know whether to change the repeating task or just its next instance.",
                        )
                    ),
                    Call("rule", series="{series}"),
                    Assistant(
                        (
                            "The rule is every {result.day} at {result.time}. Nothing changed. Should {new_time} apply to the whole rule or to just one occurrence? If just one, which date?",
                        )
                    ),
                ),
            ),
            _scheduled,
        ),
    ),
)

SIMULATIONS = {
    "rule": (direct_case, _rule),
    "occurrence": (direct_case, _occurrence),
    "journal": (direct_case, _journal),
    "set_occurrence": (direct_case, _set_occurrence),
    "set_series": (direct_case, _set_series),
}
