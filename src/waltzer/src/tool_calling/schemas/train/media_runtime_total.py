from datetime import datetime, timedelta, timezone as fixed_timezone
from decimal import Decimal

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
        yield {
            "first": str(rng.randint(2, 45)),
            "second": str(rng.randint(2, 45)),
            "third": str(rng.randint(2, 45)),
            "break1": str(rng.randint(1, 8)),
            "break2": str(rng.randint(1, 8)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(first, second, third, break1, break2):
    return str(sum(map(int, (first, second, third, break1, break2))))


PROGRAM_ZONES = {"UTC": 0, "UTC+01:00": 60, "UTC+05:30": 330, "UTC-04:00": -240}


def intermissions_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "segment_minutes": ", ".join(
                case[key] for key in ("first", "second", "third")
            ),
            "break_minutes": ", ".join(case[key] for key in ("break1", "break2")),
        }


def prepare_intermissions(*, task_id, case):
    return Decision(fields=case, arguments={"break_minutes": case["break_minutes"]})


def resolve_intermissions(break_minutes):
    return str(sum(map(int, break_minutes.split(","))))


def prepare_content(*, task_id, case):
    return Decision(fields=case, arguments={"segment_minutes": case["segment_minutes"]})


def resolve_content(segment_minutes):
    return str(sum(map(int, segment_minutes.split(","))))


def playback_cases(rng, count):
    for _ in range(count):
        yield {
            "video_minutes": str(rng.randint(3, 90)),
            "playback_speed": rng.choice(("0.75", "1.25", "1.5", "1.75", "2")),
        }


def resolve_playback(video_minutes, playback_speed):
    return f"{Decimal(video_minutes) / Decimal(playback_speed):.2f}"


def display_start_cases(rng, count):
    for _ in range(count):
        start = datetime(2026, 6, 1, tzinfo=fixed_timezone.utc) + timedelta(
            minutes=rng.randrange(60 * 24 * 30)
        )
        yield {
            "start_time": start.isoformat(timespec="minutes"),
            "timezone": rng.choice(tuple(PROGRAM_ZONES)),
        }


def resolve_display_start(start_time, timezone):
    target = fixed_timezone(timedelta(minutes=PROGRAM_ZONES[timezone]))
    return (
        datetime.fromisoformat(start_time)
        .astimezone(target)
        .isoformat(sep=" ", timespec="minutes")
    )


SCHEMA = Schema(
    id="media_runtime_total",
    tools=(
        Tool(
            id="media_runtime_total",
            names=(
                "calculate_total_runtime",
                "sum_program_runtime",
                "compute_full_runtime",
                "calculate_program_duration",
                "sum_segments_and_breaks",
                "compute_total_program_minutes",
                "calculate_combined_runtime",
                "add_program_durations",
                "determine_total_airtime",
                "sum_segment_break_minutes",
            ),
            descriptions=(
                "Add three segment durations and two breaks in minutes.",
                "Calculate combined segment and break runtime in minutes.",
                "Sum the minutes for three segments and both breaks.",
                "Determine the full program runtime including two breaks.",
                "Compute total minutes from the three segments and two interposed breaks.",
                "Add all segment and break durations to obtain the overall runtime.",
                "Calculate the combined duration of three segments plus two breaks.",
                "Find the full runtime in minutes including every segment and break.",
                "Sum three program segments and two break durations.",
                "Return the total program duration including both breaks in minutes.",
            ),
            parameters=(
                Parameter(names=("first", "first_minutes")),
                Parameter(names=("second", "second_minutes")),
                Parameter(names=("third", "third_minutes")),
                Parameter(names=("break1", "first_break_minutes")),
                Parameter(names=("break2", "second_break_minutes")),
            ),
        ),
        Tool(
            id="sum_content_segment_minutes",
            names=("sum_content_segment_minutes",),
            descriptions=("Sum segment durations without counting breaks.",),
            parameters=(Parameter(("segment_minutes",)),),
        ),
        Tool(
            id="calculate_intermission_total",
            names=("calculate_intermission_total",),
            descriptions=("Sum the durations of breaks between segments.",),
            parameters=(Parameter(("break_minutes",)),),
        ),
        Tool(
            id="estimate_playback_at_speed",
            names=("estimate_playback_at_speed",),
            descriptions=(
                "Calculate playback time for a single video at a chosen speed.",
            ),
            parameters=(Parameter(("video_minutes",)), Parameter(("playback_speed",))),
        ),
        Tool(
            id="format_program_start_time",
            names=("format_program_start_time",),
            descriptions=(
                "Format the scheduled program start time in a chosen display timezone.",
            ),
            parameters=(Parameter(("start_time",)), Parameter(("timezone",))),
        ),
    ),
    tasks=(
        Task(
            id="runtime",
            traces=(
                (
                    User(
                        (
                            "Three segments run {first}, {second}, and {third} minutes, with breaks of {break1} and {break2} minutes. What is the total runtime including both breaks?",
                            "Add segment durations {first}, {second}, and {third} minutes and breaks of {break1} and {break2} minutes. What is the full runtime?",
                            "What's the total airtime for segments of {first}, {second}, and {third} minutes plus breaks of {break1} and {break2} minutes?",
                            "A program has three segments lasting {first}, {second}, and {third} minutes and two breaks lasting {break1} and {break2} minutes. How long is it altogether?",
                            "Find the combined runtime in minutes: segments {first}, {second}, {third}; breaks {break1}, {break2}.",
                            "How many minutes should we schedule for three segments of {first}, {second}, and {third} minutes and breaks of {break1} and {break2} minutes?",
                            "Please sum the {first}-, {second}-, and {third}-minute segments and the {break1}- and {break2}-minute breaks.",
                            "Include both breaks when calculating the runtime: segments {first}, {second}, {third} minutes; breaks {break1}, {break2} minutes.",
                            "What is the overall duration of a show with {first}, {second}, and {third} minutes of segments and {break1} and {break2} minutes of breaks?",
                            "Work out the full program length in minutes from segment times {first}, {second}, {third} and break times {break1}, {break2}.",
                            "The segments last {first}, {second}, and {third} minutes. Two breaks add {break1} and {break2} minutes. What's the total?",
                            "Add up the entire broadcast: {first}, {second}, and {third} minutes for the segments, plus {break1} and {break2} minutes for breaks.",
                        )
                    ),
                    Call("media_runtime_total"),
                    Assistant(
                        ("{result} minutes.", "Total runtime: {result} minutes.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="intermissions",
            traces=(
                (
                    User(
                        (
                            "Content takes {segment_minutes} minutes by segment. Breaks take {break_minutes} minutes each. How many minutes are reserved for the breaks alone?",
                            "For segments of {segment_minutes} minutes and intermissions of {break_minutes} minutes, total only the intermissions.",
                        )
                    ),
                    Call("calculate_intermission_total"),
                    Assistant(
                        (
                            "Total break time: {result} minutes.",
                            "The intermissions add up to {result} minutes.",
                        )
                    ),
                ),
            ),
            cases=intermissions_cases,
        ),
        Task(
            id="content",
            traces=(
                (
                    User(
                        (
                            "Add the content segments of {segment_minutes} minutes and leave out the {break_minutes}-minute breaks. How long is the content itself?",
                            "What is the combined on-air content time for segments of {segment_minutes} minutes? Exclude intermissions of {break_minutes} minutes.",
                        )
                    ),
                    Call("sum_content_segment_minutes"),
                    Assistant(
                        (
                            "Content runtime: {result} minutes.",
                            "The segments themselves last {result} minutes in total.",
                        )
                    ),
                ),
            ),
            cases=intermissions_cases,
        ),
        Task(
            id="playback",
            traces=(
                (
                    User(
                        (
                            "A video is {video_minutes} minutes long. At {playback_speed}× speed, how long does it take to watch, to two decimal places in minutes?",
                            "Give the viewing time in minutes for a {video_minutes}-minute clip played at {playback_speed}×, rounded to two decimals.",
                        )
                    ),
                    Call("estimate_playback_at_speed"),
                    Assistant(
                        (
                            "Viewing time: {result} minutes.",
                            "At that speed it takes {result} minutes.",
                        )
                    ),
                ),
            ),
            cases=playback_cases,
        ),
        Task(
            id="display_start",
            traces=(
                (
                    User(
                        (
                            "Show the program start {start_time} in {timezone}, including the converted date.",
                            "For a schedule set to {timezone}, how should I display the start timestamp {start_time}?",
                        )
                    ),
                    Call("format_program_start_time"),
                    Assistant(
                        ("Program starts at {result}.", "Schedule display: {result}.")
                    ),
                ),
            ),
            cases=display_start_cases,
        ),
    ),
)


SIMULATIONS = {
    "media_runtime_total": (prepare, resolve),
    "calculate_intermission_total": (prepare_intermissions, resolve_intermissions),
    "sum_content_segment_minutes": (prepare_content, resolve_content),
    "estimate_playback_at_speed": (direct_case, resolve_playback),
    "format_program_start_time": (direct_case, resolve_display_start),
}
