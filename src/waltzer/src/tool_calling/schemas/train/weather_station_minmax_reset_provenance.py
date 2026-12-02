"""Separate daily extrema values from evidence of when their window began."""

from datetime import date, timedelta
from functools import partial
from itertools import product
from random import Random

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


STATES = ("exact", "late", "absent", "wrong_date", "early")


def _archive():
    rng = Random(62319)
    extrema, boundaries, resets, samples, clocks, cohorts = {}, {}, {}, {}, {}, {}
    grid = tuple(product(range(6), range(6), range(12)))
    refs = iter(rng.sample(range(10000, 99999), 2 * len(grid) * len(STATES)))
    for state in STATES:
        keys = cohorts[state] = []
        for a, b, c in grid:
            day_ref, profile = str(next(refs)), str(next(refs))
            keys.append(day_ref)
            day = date(2025, 1, 12) + timedelta(days=a * 6 + b)
            logged_min = 3 * 60 + 30 + 20 * c
            # Hold the nominal date and observed reset fixed across the timing cohorts.
            # Only the independently configured boundary changes.
            shift = 20 * (1 + (a + b) % 3)
            start_min = (
                logged_min - shift
                if state == "late"
                else logged_min + shift
                if state == "early"
                else logged_min
            )
            reset_day = day - timedelta(days=1) if state == "wrong_date" else day
            low, high = round(-3.5 + a + c / 10, 1), round(8.1 + b + c / 5, 1)
            extrema[day_ref] = {
                "date": str(day),
                "min_c": low,
                "max_c": high,
                "profile": profile,
            }
            boundaries[profile] = {"local_start": _time(start_min)}
            stamp = None if state == "absent" else f"{reset_day} {_time(logged_min)}"
            resets[day_ref] = {"local_reset": stamp}
            samples[day_ref] = {
                "date": str(day),
                "readings": [
                    [_time(logged_min + 75), low],
                    [_time(logged_min + 420), high],
                ],
            }
            clocks[day_ref] = {
                "date": str(day),
                "offset_s": (a - 3) * 4 + c,
                "check_local": _time(11 * 60 + b * 10 + c),
            }
    return extrema, boundaries, resets, samples, clocks, cohorts


def _time(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


EXTREMA, BOUNDARIES, RESETS, SAMPLES, CLOCKS, COHORTS = _archive()


def _cases(rng, count, state="exact"):
    for day in rng.sample(COHORTS[state], count):
        yield {"day": day}


def _extrema(day):
    return EXTREMA[day]


def _boundary(profile):
    return BOUNDARIES[profile]


def _reset(day):
    return RESETS[day]


def _samples(day):
    return SAMPLES[day]


def _clock(day):
    return CLOCKS[day]


DAY = Parameter(("day", "daily_record"))
STORED = Call("extrema", day="{day}", save_as="stored")
VALUES = "Stored min/max: {stored.min_c}/{stored.max_c} °C."
CHECK = (
    User(
        (
            "Verify which window the stored min/max for daily record {day} belong to. Check the scheduled boundary against the actual reset.",
            "Can daily record {day}'s archived extremes be credited to its scheduled weather day? Compare the setting and reset evidence.",
            "For min/max record {day}, give the values and say whether the reset supports the configured start date and time.",
        )
    ),
    STORED,
    Call("boundary", profile="{stored.profile}", save_as="config"),
    Call("reset", day="{day}", save_as="log"),
)
EXPECTED = " Expected start: {stored.date} {config.local_start} local. "
NOTES = {
    "exact": "The logged reset matches that date and time. That supports the scheduled start, not completeness of sampling.",
    "late": "The reset was {log.local_reset}, after the boundary. Do not report these as confirmed scheduled-window extremes.",
    "early": "The reset was {log.local_reset}, before the boundary. Do not report these as confirmed scheduled-window extremes.",
    "absent": "There's no reset record for this archive entry, so the configured start is unverified.",
    "wrong_date": "The reset was {log.local_reset}: the clock time matches, but the date does not. The intended start is unverified.",
}

SCHEMA = Schema(
    id="weather_station_minmax_reset_provenance",
    tools=(
        Tool(
            "extrema",
            ("stored_weather_extrema", "daily_minmax"),
            (
                "Read stored air min/max, nominal date and boundary profile.",
                "Get the archived extremes and their local-day profile reference.",
            ),
            (DAY,),
        ),
        Tool(
            "boundary",
            ("weather_day_boundary", "read_reset_schedule"),
            (
                "Read the configured start in station-local time.",
                "Look up the scheduled local reset time for a profile.",
            ),
            (Parameter(("profile", "schedule_ref")),),
        ),
        Tool(
            "reset",
            ("weather_reset_log", "read_daily_reset"),
            (
                "Read actual reset timestamp recorded against a daily entry.",
                "Find a logged local reset date and time, if present.",
            ),
            (DAY,),
        ),
        Tool(
            "samples",
            ("air_temperature_log", "read_thermometer_samples"),
            (
                "Read timestamped air readings for a daily entry.",
                "List the archived raw samples instead of the min/max rollup.",
            ),
            (DAY,),
        ),
        Tool(
            "clock",
            ("logger_clock_check", "read_clock_drift"),
            (
                "Read the logger's offset from its reference clock.",
                "Get the field clock check and its measured offset.",
            ),
            (DAY,),
        ),
    ),
    tasks=(
        *(
            Task(
                state,
                (CHECK + (Assistant((VALUES + EXPECTED + note,)),),),
                partial(_cases, state=state),
            )
            for state, note in NOTES.items()
        ),
        Task(
            "stored_only",
            (
                (
                    User(
                        (
                            "Show record {day}'s stored min/max and nominal date, without vouching for the window.",
                            "What extrema are in daily entry {day}? I only want the archive values and date label.",
                            "Read record {day}'s displayed low and high. No reset verification yet.",
                        )
                    ),
                    STORED,
                    Assistant(
                        (
                            "{stored.date} is the archive date label. "
                            + VALUES
                            + " I haven't checked the reset window.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_readings",
            (
                (
                    User(
                        (
                            "List the raw thermometer samples behind daily record {day}, with local times.",
                            "For daily record {day}, give me the source readings, not the stored low and high.",
                            "Pull the dated logger samples associated with entry {day}, rather than the rollup.",
                        )
                    ),
                    Call("samples", day="{day}"),
                    Assistant(
                        (
                            "{result.date}, station-local time and °C: {result.readings}. These are raw readings, not reset evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "clock_offset",
            (
                (
                    User(
                        (
                            "Look up the field clock offset check tied to daily record {day}.",
                            "What drift did the check for daily entry {day} measure, and when?",
                            "For record {day}, report the logger's offset against its reference clock, not the reset time.",
                        )
                    ),
                    Call("clock", day="{day}"),
                    Assistant(
                        (
                            "Clock check {result.date} at {result.check_local} local: logger minus reference was {result.offset_s} s.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, reader)
    for name, reader in (
        ("extrema", _extrema),
        ("boundary", _boundary),
        ("reset", _reset),
        ("samples", _samples),
        ("clock", _clock),
    )
}
