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
        start = rng.randrange(8 * 60, 19 * 60, 15)
        yield {
            "start": f"{start // 60:02d}:{start % 60:02d}",
            "first": rng.choice((15, 30, 45, 60)),
            "second": rng.choice((15, 30, 45, 60)),
            "third": rng.choice((15, 30, 45, 60)),
        }


def prepare(*, task_id, case):
    return Decision(
        fields=case, arguments={key: str(value) for key, value in case.items()}
    )


def resolve(start, first, second, third):
    hour, minute = map(int, start.split(":"))
    end = hour * 60 + minute + int(first) + int(second) + int(third)
    return f"{end // 60:02d}:{end % 60:02d}"


_OPENING_CUES = {
    "SHOW-16": "House lights to half",
    "SHOW-42": "Hold for the preshow announcement",
    "SHOW-57": "Fade in the stage wash",
    "SHOW-81": "Play the recorded introduction",
}


def _duration_cases(rng, count):
    for _ in range(count):
        yield {
            key: str(rng.randrange(5, 91, 5)) for key in ("first", "second", "third")
        }


def _cue_cases(rng, count):
    for _ in range(count):
        yield {"show_id": rng.choice(tuple(_OPENING_CUES))}


def _start_cases(rng, count):
    for _ in range(count):
        hour, minute = divmod(rng.randrange(0, 24 * 60, 5), 60)
        yield {"start_time": f"{hour:02d}:{minute:02d}"}


def _setup_cases(rng, count):
    for case in _start_cases(rng, count):
        yield {**case, "setup_minutes": str(rng.randrange(10, 181, 5))}


def _find_longest_segment_minutes(first, second, third):
    return f"{max(int(first), int(second), int(third))} minutes"


def _get_opening_segment_cue(show_id):
    return _OPENING_CUES[show_id]


def _calculate_show_call_time(start_time, setup_minutes):
    hour, minute = map(int, start_time.split(":"))
    call = (hour * 60 + minute - int(setup_minutes)) % (24 * 60)
    return f"{call // 60:02d}:{call % 60:02d}"


def _convert_show_start_to_12h(start_time):
    hour, minute = map(int, start_time.split(":"))
    return f"{hour % 12 or 12}:{minute:02d} {'AM' if hour < 12 else 'PM'}"


SCHEMA = Schema(
    id="events_run_of_show",
    tools=(
        Tool(
            id="events_run_of_show",
            names=(
                "calculate_performance_end",
                "run_of_show_end_time",
                "compute_show_finish_time",
                "add_performance_segments",
                "find_show_end_time",
                "calculate_segmented_event_end",
                "determine_performance_finish",
                "sum_run_of_show_durations",
                "compute_consecutive_segment_end",
                "find_performance_end_time",
            ),
            descriptions=(
                "Add consecutive segment durations to a performance start time.",
                "Calculate a performance end time from its run of show.",
                "Add three consecutive minute durations with no gaps to the start time.",
                "Determine the finish time of three back-to-back performance segments.",
                "Compute the show end from a start time and three segment lengths.",
                "Find the 24-hour end time after three consecutive segments.",
                "Calculate when a performance ends by adding its three durations.",
                "Determine the end of a gapless three-segment run of show.",
                "Add the three segment lengths to the performance start.",
                "Compute the finish time for the supplied consecutive segments.",
            ),
            parameters=(
                Parameter(names=("start", "start_time")),
                Parameter(names=("first", "first_minutes")),
                Parameter(names=("second", "second_minutes")),
                Parameter(names=("third", "third_minutes")),
            ),
        ),
        Tool(
            id="get_opening_segment_cue",
            names=("get_opening_segment_cue",),
            descriptions=("Read the cue text for a show's opening segment.",),
            parameters=(Parameter(("show_id",)),),
        ),
        Tool(
            id="calculate_show_call_time",
            names=("calculate_show_call_time",),
            descriptions=("Subtract setup time from the scheduled start.",),
            parameters=(
                Parameter(("start_time",)),
                Parameter(("setup_minutes",)),
            ),
        ),
        Tool(
            id="find_longest_segment_minutes",
            names=("find_longest_segment_minutes",),
            descriptions=("Return the length of the longest show segment.",),
            parameters=(
                Parameter(("first",)),
                Parameter(("second",)),
                Parameter(("third",)),
            ),
        ),
        Tool(
            id="convert_show_start_to_12h",
            names=("convert_show_start_to_12h",),
            descriptions=("Format the opening time using AM or PM.",),
            parameters=(Parameter(("start_time",)),),
        ),
    ),
    tasks=(
        Task(
            id="end",
            traces=(
                (
                    User(
                        (
                            "A performance starts at {start}. Its three consecutive segments last {first}, {second}, and {third} minutes, with no gaps. Give the end time in 24-hour HH:MM format.",
                            "Starting at {start}, a performance has consecutive segments of {first}, {second}, and {third} minutes with no gaps. When does it end? Use 24-hour HH:MM.",
                            "The show begins at {start} and runs for {first}, {second}, and {third} minutes in consecutive segments without gaps. Give its end in 24-hour HH:MM.",
                            "Calculate the 24-hour HH:MM end time for a {start} start and three back-to-back segments of {first}, {second}, and {third} minutes.",
                            "A performance starts at {start}; its consecutive gapless segments last {first}, {second}, and {third} minutes. When does it finish in 24-hour HH:MM?",
                            "Add three consecutive segments of {first}, {second}, and {third} minutes to the {start} start, with no gaps. Report the end in 24-hour HH:MM.",
                            "What is the 24-hour HH:MM finish time if the performance starts at {start} and has gapless segments of {first}, {second}, and {third} minutes?",
                            "Run of show: start {start}, then {first}, {second}, and {third} minutes back-to-back. Give the finish time in 24-hour HH:MM.",
                            "Starting at {start}, three segments take {first}, {second}, and {third} minutes consecutively without gaps. Calculate the 24-hour HH:MM end time.",
                            "Find the performance end in 24-hour HH:MM: start {start}, segment lengths {first}, {second}, and {third} minutes, no gaps.",
                            "The show starts at {start} and has three consecutive segments lasting {first}, {second}, and {third} minutes. With no gaps, when does it end in 24-hour HH:MM?",
                            "For a {start} start followed by uninterrupted segments of {first}, {second}, and {third} minutes, report the finish in 24-hour HH:MM.",
                        )
                    ),
                    Call("events_run_of_show"),
                    Assistant(("Ends at {result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_longest_segment_minutes",
            traces=(
                (
                    User(
                        (
                            "The three segments last {first}, {second}, and {third} minutes. How long is the longest?",
                            "From show blocks of {first}, {second}, and {third} minutes, give the maximum duration.",
                        )
                    ),
                    Call("find_longest_segment_minutes"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_duration_cases,
        ),
        Task(
            id="get_opening_segment_cue",
            traces=(
                (
                    User(
                        (
                            "What exact cue opens {show_id} in the sample stage notes?",
                            "Read me the first cue from the fictional cue sheet for {show_id}.",
                        )
                    ),
                    Call("get_opening_segment_cue"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_cue_cases,
        ),
        Task(
            id="calculate_show_call_time",
            traces=(
                (
                    User(
                        (
                            "The performance starts at {start_time}, and setup takes {setup_minutes} minutes. When should the crew arrive? Give 24-hour clock time.",
                            "Give the crew’s setup start in HH:MM, exactly {setup_minutes} minutes before the {start_time} opening.",
                        )
                    ),
                    Call("calculate_show_call_time"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_setup_cases,
        ),
        Task(
            id="convert_show_start_to_12h",
            traces=(
                (
                    User(
                        (
                            "The show starts at {start_time} on a 24-hour clock. What start time goes on an AM/PM poster?",
                            "Put the {start_time} opening time in 12-hour format with a meridiem.",
                        )
                    ),
                    Call("convert_show_start_to_12h"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_start_cases,
        ),
    ),
)


SIMULATIONS = {
    "events_run_of_show": (prepare, resolve),
    "find_longest_segment_minutes": (direct_case, _find_longest_segment_minutes),
    "get_opening_segment_cue": (direct_case, _get_opening_segment_cue),
    "calculate_show_call_time": (direct_case, _calculate_show_call_time),
    "convert_show_start_to_12h": (direct_case, _convert_show_start_to_12h),
}
