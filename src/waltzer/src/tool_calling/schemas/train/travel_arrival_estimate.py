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
        departure = rng.randrange(0, 24 * 60, 5)
        yield {
            "departure": f"{departure // 60:02d}:{departure % 60:02d}",
            "duration": str(rng.randrange(5, 361, 5)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def boarding_time_cases(rng, count):
    for index in range(count):
        lead_minutes = rng.randrange(15, 91, 5)
        if index % 3 == 0:
            departure = rng.randrange(0, lead_minutes, 5)
        else:
            departure = rng.randrange(lead_minutes, 1440, 5)
        yield {
            "departure": f"{departure // 60:02d}:{departure % 60:02d}",
            "lead_minutes": str(lead_minutes),
        }


def departure_clock_cases(rng, count):
    for case in cases(rng, count):
        yield {"departure": case["departure"]}


def exit_time_cases(rng, count):
    for index in range(count):
        arrival = rng.randrange(1410, 1440) if index % 3 == 0 else rng.randrange(1440)
        yield {
            "arrival": f"{arrival // 60:02d}:{arrival % 60:02d}",
            "exit_minutes": str(rng.randrange(5, 61, 5)),
        }


def travel_duration_cases(rng, count):
    for _ in range(count):
        yield {"duration": str(rng.randrange(5, 481))}


def clock_minutes(clock):
    hour, minute = map(int, clock.split(":"))
    return 60 * hour + minute


def resolve_boarding_time(departure, lead_minutes):
    day, clock = divmod(clock_minutes(departure) - int(lead_minutes), 1440)
    return f"{clock // 60:02d}:{clock % 60:02d}, {'previous day' if day < 0 else 'same day'}"


def resolve_departure_clock(departure):
    hours, minutes = divmod(clock_minutes(departure), 60)
    return f"{hours % 12 or 12}:{minutes:02d} {'AM' if hours < 12 else 'PM'}"


def resolve_station_exit(arrival, exit_minutes):
    day, clock = divmod(clock_minutes(arrival) + int(exit_minutes), 1440)
    return f"{clock // 60:02d}:{clock % 60:02d}, {'next day' if day else 'same day'}"


def resolve_travel_hours(duration):
    return f"{int(duration) / 60:.2f} hours"


SCHEMA = Schema(
    id="travel_arrival_estimate",
    tools=(
        Tool(
            id="travel_arrival_estimate",
            names=(
                "estimate_arrival",
                "calculate_arrival_time",
                "compute_arrival_time",
                "find_arrival_time",
                "determine_arrival_clock",
                "add_trip_duration",
                "estimate_trip_arrival",
                "calculate_trip_arrival",
                "derive_arrival_time",
                "compute_trip_arrival",
            ),
            descriptions=(
                "Add minutes to a departure clock time and indicate same or next day.",
                "Calculate the arrival clock time and day from a departure and duration.",
                "Determine when a trip arrives given its departure and duration in minutes.",
                "Compute arrival time, marking a next-day arrival when applicable.",
                "Find the arrival clock time after a specified number of minutes.",
                "Add a trip duration in minutes to the departure time.",
                "Estimate trip arrival and whether it falls on the next day.",
                "Return the arrival time and same-day or next-day status.",
                "Calculate a trip arrival from a clock departure and minute duration.",
                "Derive the arrival clock and day relative to departure.",
            ),
            parameters=(
                Parameter(names=("departure", "departure_time")),
                Parameter(names=("duration", "duration_minutes")),
            ),
        ),
        Tool(
            id="format_departure_clock",
            names=("format_departure_clock",),
            descriptions=("Format a departure time as a 12-hour clock reading.",),
            parameters=(Parameter(("departure",)),),
        ),
        Tool(
            id="calculate_trip_end_from_boarding",
            names=("calculate_trip_end_from_boarding",),
            descriptions=(
                "Estimate deboarding time by adding a station exit buffer after arrival.",
            ),
            parameters=(Parameter(("arrival",)), Parameter(("exit_minutes",))),
        ),
        Tool(
            id="convert_travel_minutes_to_hours",
            names=("convert_travel_minutes_to_hours",),
            descriptions=("Express the trip duration in decimal hours.",),
            parameters=(Parameter(("duration",)),),
        ),
        Tool(
            id="calculate_boarding_open_time",
            names=("calculate_boarding_open_time",),
            descriptions=(
                "Find when boarding opens by subtracting a lead time from departure.",
            ),
            parameters=(Parameter(("departure",)), Parameter(("lead_minutes",))),
        ),
    ),
    tasks=(
        Task(
            id="arrival",
            traces=(
                (
                    User(
                        (
                            "A trip leaves at {departure} and takes {duration} minutes. When does it arrive? Say if it is the next day.",
                            "Calculate the arrival time for a {duration}-minute trip departing at {departure}, including whether it arrives the same or next day.",
                            "Depart at {departure} for {duration} minutes. Give the arrival clock time and whether it is the same or next day.",
                            "What clock time and relative day result from leaving at {departure} and traveling {duration} minutes?",
                            "Add {duration} minutes to {departure} and report the arrival time with same-day or next-day status.",
                            "Find when a trip departing {departure} arrives after {duration} minutes; specify same or next day.",
                            "A {duration}-minute journey starts at {departure}. Provide its arrival time and day relative to departure.",
                            "Calculate the clock arrival for departure {departure} and duration {duration} minutes, indicating whether the day changes.",
                            "For a departure at {departure}, determine the arrival after {duration} minutes and label it same day or next day.",
                            "How late does a {duration}-minute trip departing at {departure} arrive? Include whether arrival is next day.",
                            "Report the arrival clock and same/next-day label for {departure} plus {duration} minutes.",
                            "Starting at {departure}, travel lasts {duration} minutes. Calculate the arrival clock and whether it falls on the next day.",
                        )
                    ),
                    Call("travel_arrival_estimate"),
                    Assistant(
                        ("Arrival is {result}.", "The trip arrives at {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_boarding_open_time",
            traces=(
                (
                    User(
                        (
                            "The trip departs at {departure}; boarding starts {lead_minutes} minutes before departure. When does boarding open? Say whether it is the same or previous day.",
                            "Subtract {lead_minutes} minutes from the {departure} departure to find the boarding start. Include the day relative to departure.",
                        )
                    ),
                    Call("calculate_boarding_open_time"),
                    Assistant(
                        ("Boarding opens at {result}.", "Boarding start: {result}.")
                    ),
                ),
            ),
            cases=boarding_time_cases,
        ),
        Task(
            id="format_departure_clock",
            traces=(
                (
                    User(
                        (
                            "Rewrite the 24-hour departure time {departure} in 12-hour format with AM or PM.",
                            "What is {departure} as a 12-hour departure time? Keep the minutes and include AM or PM.",
                        )
                    ),
                    Call("format_departure_clock"),
                    Assistant(
                        ("Departure: {result}.", "The departure clock reads {result}.")
                    ),
                ),
            ),
            cases=departure_clock_cases,
        ),
        Task(
            id="calculate_trip_end_from_boarding",
            traces=(
                (
                    User(
                        (
                            "The vehicle arrives at {arrival}. Allow {exit_minutes} minutes to get out of the station; when will you exit? Include whether it is the same or next day.",
                            "What clock time will you reach the station exit if arrival is {arrival} and deboarding plus the walk takes {exit_minutes} minutes? State the day relative to arrival.",
                        )
                    ),
                    Call("calculate_trip_end_from_boarding"),
                    Assistant(
                        (
                            "Station exit estimate: {result}.",
                            "Expect to exit at {result}.",
                        )
                    ),
                ),
            ),
            cases=exit_time_cases,
        ),
        Task(
            id="convert_travel_minutes_to_hours",
            traces=(
                (
                    User(
                        (
                            "Express a trip of {duration} minutes in decimal hours to two decimal places.",
                            "How many hours is {duration} minutes of travel? Give a decimal rounded to two places, not separate hours and minutes.",
                        )
                    ),
                    Call("convert_travel_minutes_to_hours"),
                    Assistant(("Trip duration: {result}.", "The trip takes {result}.")),
                ),
            ),
            cases=travel_duration_cases,
        ),
    ),
)


def resolve(departure, duration):
    hours, minutes = map(int, departure.split(":"))
    total = hours * 60 + minutes + int(duration)
    day = "next day" if total >= 1440 else "same day"
    total %= 1440
    return f"{total // 60:02d}:{total % 60:02d} ({day})"


SIMULATIONS = {
    "travel_arrival_estimate": (prepare, resolve),
    "calculate_boarding_open_time": (direct_case, resolve_boarding_time),
    "format_departure_clock": (direct_case, resolve_departure_clock),
    "calculate_trip_end_from_boarding": (direct_case, resolve_station_exit),
    "convert_travel_minutes_to_hours": (direct_case, resolve_travel_hours),
}
