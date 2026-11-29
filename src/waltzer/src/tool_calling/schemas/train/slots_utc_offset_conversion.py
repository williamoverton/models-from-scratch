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
        local = datetime(2026, 1, 1) + timedelta(minutes=30 * rng.randrange(365 * 48))
        source, destination = rng.sample(
            (-12, -8, -5, -3, 0, 1, 3, 5, 8, 10, 12, 14), 2
        )
        yield {
            "local": local.isoformat(timespec="minutes"),
            "source_offset": str(source),
            "destination_offset": str(destination),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(local, source_offset, destination_offset):
    converted = datetime.fromisoformat(local) + timedelta(
        hours=int(destination_offset) - int(source_offset)
    )
    return f"Destination local time: {converted.isoformat(timespec='minutes')}."


def offset_gap_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "source_offset": case["source_offset"],
            "destination_offset": case["destination_offset"],
        }


def resolve_offset_gap(source_offset, destination_offset):
    return f"{int(destination_offset) - int(source_offset):+d} hours"


def annotate_cases(rng, count):
    for case in cases(rng, count):
        yield {"local": case["local"], "source_offset": case["source_offset"]}


def resolve_annotate(local, source_offset):
    return f"{local}{int(source_offset):+03d}:00"


def rounded_cases(rng, count):
    for _ in range(count):
        local = datetime(2026, 1, 1) + timedelta(minutes=rng.randrange(365 * 24 * 60))
        yield {"local": local.isoformat(timespec="minutes")}


def resolve_rounded(local):
    timestamp = datetime.fromisoformat(local) + timedelta(minutes=30)
    return timestamp.replace(minute=0).isoformat(timespec="minutes")


_OFFSET_FIXTURES = {
    "Europe/London": {"2026-01-15": 0, "2026-07-15": 1, "2026-11-15": 0},
    "America/New_York": {"2026-01-15": -5, "2026-07-15": -4, "2026-11-15": -5},
    "Asia/Kolkata": {"2026-01-15": 5.5, "2026-07-15": 5.5, "2026-11-15": 5.5},
    "Australia/Sydney": {"2026-01-15": 11, "2026-07-15": 10, "2026-11-15": 11},
}


def zone_offset_cases(rng, count):
    for _ in range(count):
        zone = rng.choice(tuple(_OFFSET_FIXTURES))
        yield {"zone": zone, "date": rng.choice(tuple(_OFFSET_FIXTURES[zone]))}


def resolve_zone_offset(zone, date):
    return f"{_OFFSET_FIXTURES[zone][date]:+g} hours"


SCHEMA = Schema(
    id="schedule_convert_explicit_utc_offsets",
    tools=(
        Tool(
            id="schedule_convert_explicit_utc_offsets",
            names=(
                "convert_offset_time",
                "translate_local_time",
                "convert_fixed_offset_timestamp",
                "shift_between_utc_offsets",
                "calculate_destination_local_time",
                "translate_fixed_offset_datetime",
                "convert_utc_offset_datetime",
                "find_local_time_at_offset",
                "adjust_timestamp_for_offset",
                "convert_local_datetime_offsets",
            ),
            descriptions=(
                "Convert a local timestamp using explicit UTC offsets in hours.",
                "Translate between two fixed UTC offsets.",
                "Find the destination date and time from a local timestamp and two fixed hourly UTC offsets.",
                "Shift a local datetime from one explicit UTC offset to another.",
                "Calculate a destination local timestamp using source and destination offsets in hours.",
                "Translate a date and time between fixed offsets without daylight-saving rules.",
                "Convert a local datetime between specified UTC offsets, preserving date changes.",
                "Apply the difference between two fixed UTC offsets to a local timestamp.",
                "Determine local date and time at a destination offset from a source offset.",
                "Adjust a timestamp using explicit source and destination UTC offsets.",
            ),
            parameters=(
                Parameter(names=("local", "local_time")),
                Parameter(names=("source_offset", "from_utc_offset")),
                Parameter(names=("destination_offset", "to_utc_offset")),
            ),
        ),
        Tool(
            id="show_offset_gap",
            names=("show_offset_gap",),
            descriptions=(
                "Give the signed difference in hours between two fixed UTC offsets.",
            ),
            parameters=(
                Parameter(("source_offset",)),
                Parameter(("destination_offset",)),
            ),
        ),
        Tool(
            id="annotate_local_offset",
            names=("annotate_local_offset",),
            descriptions=(
                "Attach a UTC offset label without changing the local date or clock reading.",
            ),
            parameters=(Parameter(("local",)), Parameter(("source_offset",))),
        ),
        Tool(
            id="lookup_zone_offset",
            names=("lookup_zone_offset",),
            descriptions=(
                "Look up the offset of a named time zone on a specified date.",
            ),
            parameters=(Parameter(("zone",)), Parameter(("date",))),
        ),
        Tool(
            id="round_local_time_to_hour",
            names=("round_local_time_to_hour",),
            descriptions=(
                "Round a local timestamp to the nearest hour without changing time zones.",
            ),
            parameters=(Parameter(("local",)),),
        ),
    ),
    tasks=(
        Task(
            id="convert",
            traces=(
                (
                    User(
                        (
                            "Convert {local} from UTC offset {source_offset} hours to UTC offset {destination_offset} hours. Use fixed offsets, not daylight-saving rules; include the date.",
                            "At fixed UTC offset {source_offset} hours the local timestamp is {local}. What is the local date and time at fixed UTC offset {destination_offset} hours?",
                            "Translate {local} from fixed UTC{source_offset} hours to fixed UTC{destination_offset} hours, including the date.",
                            "Find the destination date and time for {local}, shifting from fixed UTC offset {source_offset} hours to {destination_offset} hours.",
                            "What local date and time corresponds to {local} at UTC offset {source_offset} hours in fixed offset {destination_offset} hours?",
                            "Convert the local datetime {local} from offset {source_offset} to {destination_offset} hours; offsets are fixed, including across dates.",
                            "Using fixed hourly offsets, convert {local} from UTC {source_offset} to UTC {destination_offset}, returning date and time.",
                            "At UTC offset {source_offset} hours it is {local}; give the date and time at fixed UTC offset {destination_offset} hours.",
                            "Shift {local} from source UTC offset {source_offset} hours to destination UTC offset {destination_offset} hours without daylight-saving rules, preserving date changes.",
                            "Calculate the destination local datetime for {local} using fixed source offset {source_offset} hours and destination offset {destination_offset} hours.",
                            "Express {local} at UTC offset {source_offset} hours in UTC offset {destination_offset} hours; use fixed offsets and include the date.",
                            "Convert the date and time {local} between fixed UTC offsets {source_offset} and {destination_offset} hours, respectively.",
                        )
                    ),
                    Call("schedule_convert_explicit_utc_offsets"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="offset_gap",
            traces=(
                (
                    User(
                        (
                            "From UTC offset {source_offset} hours to UTC offset {destination_offset} hours, what is the signed difference? No timestamp conversion.",
                            "Subtract the source offset ({source_offset} hours) from the destination offset ({destination_offset} hours) and keep the sign.",
                        )
                    ),
                    Call("show_offset_gap"),
                    Assistant(
                        (
                            "Signed offset gap: {result}.",
                            "Destination minus source: {result}.",
                        )
                    ),
                ),
            ),
            cases=offset_gap_cases,
        ),
        Task(
            id="annotate",
            traces=(
                (
                    User(
                        (
                            "Label local timestamp {local} with its existing UTC offset of {source_offset} hours. Keep the date and time exactly as shown.",
                            "Append the explicit UTC offset ({source_offset} hours) to {local} without converting the clock reading.",
                        )
                    ),
                    Call("annotate_local_offset"),
                    Assistant(
                        (
                            "Offset-labeled timestamp: {result}.",
                            "The timestamp with its offset is {result}.",
                        )
                    ),
                ),
            ),
            cases=annotate_cases,
        ),
        Task(
            id="rounded",
            traces=(
                (
                    User(
                        (
                            "Round {local} to the nearest local hour, rounding a half hour up. Give the resulting date and time.",
                            "For the local timestamp {local}, round to the closest clock hour; round minutes at 30 or above up to the next hour.",
                        )
                    ),
                    Call("round_local_time_to_hour"),
                    Assistant(
                        (
                            "Rounded local time: {result}.",
                            "The nearest local hour is {result}.",
                        )
                    ),
                ),
            ),
            cases=rounded_cases,
        ),
        Task(
            id="zone_offset",
            traces=(
                (
                    User(
                        (
                            "As of {date}, what signed UTC offset does the sample time-zone table show for {zone}?",
                            "Give the offset from UTC in hours for {zone} on {date}. I’m not converting a timestamp.",
                        )
                    ),
                    Call("lookup_zone_offset"),
                    Assistant(
                        (
                            "Recorded UTC offset: {result}.",
                            "The zone was at {result} relative to UTC.",
                        )
                    ),
                ),
            ),
            cases=zone_offset_cases,
        ),
    ),
)


SIMULATIONS = {
    "schedule_convert_explicit_utc_offsets": (prepare, resolve),
    "show_offset_gap": (direct_case, resolve_offset_gap),
    "annotate_local_offset": (direct_case, resolve_annotate),
    "round_local_time_to_hour": (direct_case, resolve_rounded),
    "lookup_zone_offset": (direct_case, resolve_zone_offset),
}
