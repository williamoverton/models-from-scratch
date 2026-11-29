from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        start = rng.randrange(6 * 60, 21 * 60, 5)
        duration = rng.randrange(1, min(180, 23 * 60 + 59 - start) // 5 + 1) * 5
        yield {
            "duration": str(duration),
            "start": f"{start // 60:02d}:{start % 60:02d}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


CLEANUP_MINUTES = {
    "consultation": 5,
    "fitting": 15,
    "portrait session": 20,
    "repair intake": 10,
}


def cases_calculate_appointment_midpoint(rng, count):
    for _ in range(count):
        start = rng.randrange(6 * 60, 21 * 60, 5)
        yield {
            "start_time": f"{start // 60:02d}:{start % 60:02d}",
            "duration_minutes": str(2 * rng.randint(5, 75)),
        }


def calculate_appointment_midpoint(start_time, duration_minutes):
    return resolve(int(duration_minutes) // 2, start_time)


def cases_get_appointment_buffer(rng, count):
    for _ in range(count):
        yield {"appointment_type": rng.choice(tuple(CLEANUP_MINUTES))}


def get_appointment_buffer(appointment_type):
    return str(CLEANUP_MINUTES[appointment_type])


def cases_subtract_setup_duration(rng, count):
    for _ in range(count):
        start = rng.randrange(7 * 60, 22 * 60, 5)
        yield {
            "start_time": f"{start // 60:02d}:{start % 60:02d}",
            "setup_minutes": str(rng.randint(5, 90)),
        }


def subtract_setup_duration(start_time, setup_minutes):
    return resolve(-int(setup_minutes), start_time)


def cases_round_time_to_booking_grid(rng, count):
    for _ in range(count):
        minute = rng.randrange(6 * 60, 23 * 60)
        yield {
            "time": f"{minute // 60:02d}:{minute % 60:02d}",
            "interval_minutes": rng.choice(("5", "10", "15", "20", "30")),
        }


def round_time_to_booking_grid(time, interval_minutes):
    hours, minutes = map(int, time.split(":"))
    interval = int(interval_minutes)
    return resolve((-(hours * 60 + minutes)) % interval, time)


SCHEMA = Schema(
    id="appointment_end",
    tools=(
        Tool(
            id="appointment_end",
            names=(
                "appointment_end",
                "finish_time",
                "calculate_appointment_end",
                "compute_visit_end",
                "add_appointment_minutes",
                "find_end_time",
                "get_appointment_finish",
                "derive_visit_end_time",
                "calculate_finish_time",
                "appointment_end_time",
            ),
            descriptions=(
                "Calculate the end time of a same-day appointment from its start and duration in minutes.",
                "Add minutes to an appointment start time.",
                "Find when a same-day appointment ends given its start and length in minutes.",
                "Compute the finish time from a start time and minute duration.",
                "Determine an appointment's end by adding its duration to its start.",
                "Return the same-day end time for a timed appointment.",
                "Work out a visit's finishing time using its starting time and duration.",
                "Calculate a clock end time from appointment start and elapsed minutes.",
                "Add a minute duration to a same-day appointment's start.",
                "Find the finishing clock time of an appointment.",
            ),
            parameters=(
                Parameter(names=("duration", "minutes")),
                Parameter(names=("start", "start_time")),
            ),
        ),
        Tool(
            id="get_appointment_buffer",
            names=("get_appointment_buffer",),
            descriptions=(
                "Return the cleanup time configured after an appointment type.",
            ),
            parameters=(Parameter(("appointment_type",)),),
        ),
        Tool(
            id="calculate_appointment_midpoint",
            names=("calculate_appointment_midpoint",),
            descriptions=("Find the clock time halfway through an appointment.",),
            parameters=(Parameter(("start_time",)), Parameter(("duration_minutes",))),
        ),
        Tool(
            id="subtract_setup_duration",
            names=("subtract_setup_duration",),
            descriptions=("Find the setup start before an appointment time.",),
            parameters=(Parameter(("start_time",)), Parameter(("setup_minutes",))),
        ),
        Tool(
            id="round_time_to_booking_grid",
            names=("round_time_to_booking_grid",),
            descriptions=("Round a clock time up to the next booking-grid minute.",),
            parameters=(Parameter(("time",)), Parameter(("interval_minutes",))),
        ),
    ),
    tasks=(
        Task(
            id="end",
            traces=(
                (
                    User(
                        (
                            "An appointment starts at {start} and lasts {duration} minutes. When does it end?",
                            "Find the end time for {start} plus {duration} minutes.",
                            "What time does a {duration}-minute appointment beginning at {start} finish?",
                            "Add {duration} minutes to {start} to find the appointment end.",
                            "Calculate the finish time of a visit starting at {start} with duration {duration} minutes.",
                            "A visit begins at {start} for {duration} minutes; when is it over?",
                            "Determine the end clock time for {start} and a length of {duration} minutes.",
                            "Starting at {start}, when will an appointment lasting {duration} minutes end?",
                            "Work out the finishing time after {duration} minutes from {start}.",
                            "Give the end time of an appointment that starts at {start} and runs {duration} minutes.",
                            "How late does a {duration}-minute visit starting at {start} go?",
                            "Compute the appointment end by adding {duration} minutes to {start}.",
                        )
                    ),
                    Call("appointment_end"),
                    Assistant(("It ends at {result}.", "The end time is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_appointment_midpoint",
            traces=(
                (
                    User(
                        (
                            "A {duration_minutes}-minute appointment starts at {start_time}. When should I set a halfway reminder?",
                            "What clock time marks the halfway point of a visit beginning at {start_time} and lasting {duration_minutes} minutes?",
                        )
                    ),
                    Call("calculate_appointment_midpoint"),
                    Assistant(("Halfway is at {result}.", "{result}")),
                ),
            ),
            cases=cases_calculate_appointment_midpoint,
        ),
        Task(
            id="get_appointment_buffer",
            traces=(
                (
                    User(
                        (
                            "How many cleanup minutes are blocked after a {appointment_type}?",
                            "Read the scheduling settings: what is the cleanup buffer for a {appointment_type}?",
                        )
                    ),
                    Call("get_appointment_buffer"),
                    Assistant(("Allow {result} minutes of cleanup.", "{result}")),
                ),
            ),
            cases=cases_get_appointment_buffer,
        ),
        Task(
            id="subtract_setup_duration",
            traces=(
                (
                    User(
                        (
                            "The appointment starts at {start_time}, and setup takes {setup_minutes} minutes. When should setup begin?",
                            "I need {setup_minutes} minutes of prep before a visit at {start_time}. Give the latest time I can start setup.",
                        )
                    ),
                    Call("subtract_setup_duration"),
                    Assistant(("Start setting up at {result}.", "{result}")),
                ),
            ),
            cases=cases_subtract_setup_duration,
        ),
        Task(
            id="round_time_to_booking_grid",
            traces=(
                (
                    User(
                        (
                            "Round {time} up to the nearest slot on a {interval_minutes}-minute booking grid anchored at midnight. Keep it if it is already on the grid.",
                            "The booking calendar uses slots every {interval_minutes} minutes from midnight. What is the first slot at or after {time}?",
                        )
                    ),
                    Call("round_time_to_booking_grid"),
                    Assistant(("The booking slot is {result}.", "{result}")),
                ),
            ),
            cases=cases_round_time_to_booking_grid,
        ),
    ),
)


def resolve(duration, start):
    hours, minutes = map(int, start.split(":"))
    total = hours * 60 + minutes + int(duration)
    return f"{total // 60:02d}:{total % 60:02d}"


SIMULATIONS = {
    "appointment_end": (prepare, resolve),
    "calculate_appointment_midpoint": (prepare, calculate_appointment_midpoint),
    "get_appointment_buffer": (prepare, get_appointment_buffer),
    "subtract_setup_duration": (prepare, subtract_setup_duration),
    "round_time_to_booking_grid": (prepare, round_time_to_booking_grid),
}
