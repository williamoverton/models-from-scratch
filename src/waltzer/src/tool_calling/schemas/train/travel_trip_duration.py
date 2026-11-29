from datetime import datetime, timedelta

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
        departure = datetime(2026, 1, 1) + timedelta(
            minutes=rng.randrange(365 * 24 * 60)
        )
        arrival = departure + timedelta(minutes=rng.randint(1, 3000))
        yield {
            "departure": departure.isoformat(timespec="minutes"),
            "arrival": arrival.isoformat(timespec="minutes"),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(departure, arrival):
    duration = datetime.fromisoformat(arrival) - datetime.fromisoformat(departure)
    minutes = int(duration.total_seconds() // 60)
    return f"{minutes} minutes"


def motion_cases(rng, count):
    for _ in range(count):
        duration = rng.randint(20, 360)
        yield {
            "duration": str(duration),
            "stopped_minutes": str(rng.randint(0, duration)),
        }


def speed_cases(rng, count):
    for _ in range(count):
        yield {
            "duration": str(rng.randint(15, 360)),
            "distance_km": str(rng.randint(5, 450)),
        }


def resolve_count_calendar_date_changes(departure, arrival):
    days = (
        datetime.fromisoformat(arrival).date()
        - datetime.fromisoformat(departure).date()
    ).days
    return str(days)


def resolve_format_trip_timestamps(departure, arrival):
    start = datetime.fromisoformat(departure).strftime("%H:%M")
    end = datetime.fromisoformat(arrival).strftime("%H:%M")
    return f"departure {start}, arrival {end}"


def resolve_calculate_active_motion_minutes(duration, stopped_minutes):
    return f"{int(duration) - int(stopped_minutes)} minutes"


def resolve_estimate_trip_average_speed(duration, distance_km):
    speed = int(distance_km) * 60 / int(duration)
    return f"{speed:.1f} km/h"


SCHEMA = Schema(
    id="travel_trip_duration_minutes",
    tools=(
        Tool(
            id="travel_trip_duration_minutes",
            names=(
                "calculate_trip_duration",
                "measure_journey_time",
                "compute_trip_minutes",
                "calculate_elapsed_minutes",
                "get_journey_duration",
                "determine_trip_duration",
                "find_elapsed_trip_time",
                "compute_journey_minutes",
                "derive_trip_duration",
                "measure_trip_minutes",
            ),
            descriptions=(
                "Calculate elapsed minutes between same-timezone departure and arrival.",
                "Return journey duration in minutes from two same-timezone timestamps.",
                "Compute the minutes elapsed from departure to arrival.",
                "Determine trip length in minutes using same-timezone timestamps.",
                "Find elapsed journey time in minutes.",
                "Calculate duration between departure and arrival timestamps in minutes.",
                "Measure the interval from trip departure to arrival in minutes.",
                "Derive the trip duration from two same-timezone timestamps.",
                "Return the elapsed minutes for a journey.",
                "Compute trip duration in minutes from departure and arrival.",
            ),
            parameters=(
                Parameter(names=("departure", "departure_time")),
                Parameter(names=("arrival", "arrival_time")),
            ),
        ),
        Tool(
            id="count_calendar_date_changes",
            names=("count_calendar_date_changes",),
            descriptions=(
                "Count midnight boundaries crossed between departure and arrival.",
            ),
            parameters=(Parameter(("departure",)), Parameter(("arrival",))),
        ),
        Tool(
            id="format_trip_timestamps",
            names=("format_trip_timestamps",),
            descriptions=(
                "Format departure and arrival clock times for display without measuring elapsed time.",
            ),
            parameters=(Parameter(("departure",)), Parameter(("arrival",))),
        ),
        Tool(
            id="calculate_active_motion_minutes",
            names=("calculate_active_motion_minutes",),
            descriptions=(
                "Subtract scheduled stops from an already known trip duration.",
            ),
            parameters=(Parameter(("duration",)), Parameter(("stopped_minutes",))),
        ),
        Tool(
            id="estimate_trip_average_speed",
            names=("estimate_trip_average_speed",),
            descriptions=("Calculate speed from elapsed time and distance traveled.",),
            parameters=(Parameter(("duration",)), Parameter(("distance_km",))),
        ),
    ),
    tasks=(
        Task(
            id="duration",
            traces=(
                (
                    User(
                        (
                            "A trip departs at {departure} and arrives at {arrival}, both in the same timezone. What is its duration in minutes?",
                            "Calculate elapsed minutes from {departure} to {arrival}; both timestamps use the same timezone.",
                            "How many minutes elapse between departure {departure} and arrival {arrival}? Both use the same timezone.",
                            "With departure at {departure} and arrival at {arrival} in one timezone, calculate the journey duration in minutes.",
                            "Find the elapsed trip minutes: departure {departure}, arrival {arrival}; timestamps share a timezone.",
                            "The same-timezone timestamps are {departure} for departure and {arrival} for arrival. Compute duration in minutes.",
                            "Measure the journey in minutes from {departure} to {arrival}; the timestamps are in the same timezone.",
                            "A journey runs from {departure} to {arrival}, both in the same timezone. Determine its length in minutes.",
                            "Calculate how many minutes the trip takes when it leaves {departure} and arrives {arrival}, with a common timezone.",
                            "Given same-timezone departure {departure} and arrival {arrival}, report elapsed minutes.",
                            "What is the minute interval from {departure} departure to {arrival} arrival? Both times share a timezone.",
                            "Work out trip duration in minutes using departure {departure} and arrival {arrival}, in the same timezone.",
                        )
                    ),
                    Call("travel_trip_duration_minutes"),
                    Assistant(("The trip lasts {result}.", "Duration: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_calendar_date_changes",
            traces=(
                (
                    User(
                        (
                            "How many local midnights pass between {departure} and {arrival}? The timestamps use the same timezone; count midnight at arrival if applicable.",
                            "For a trip leaving at {departure} and arriving at {arrival} in one timezone, how many calendar dates advance after departure through arrival?",
                        )
                    ),
                    Call("count_calendar_date_changes"),
                    Assistant(
                        (
                            "Local midnight crossings: {result}.",
                            "Number of date changes: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="format_trip_timestamps",
            traces=(
                (
                    User(
                        (
                            "Show only the 24-hour clock times for departure {departure} and arrival {arrival}, keeping the two labels.",
                            "From departure {departure} and arrival {arrival}, print labeled clock times as HH:MM without dates or an elapsed time.",
                        )
                    ),
                    Call("format_trip_timestamps"),
                    Assistant(
                        ("Trip clock times: {result}.", "The itinerary shows {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_active_motion_minutes",
            traces=(
                (
                    User(
                        (
                            "The trip lasts {duration} minutes, including {stopped_minutes} minutes stopped. How many minutes was it moving?",
                            "From a total duration of {duration} minutes, subtract {stopped_minutes} stationary minutes to find motion time.",
                        )
                    ),
                    Call("calculate_active_motion_minutes"),
                    Assistant(
                        (
                            "The trip was moving for {result}.",
                            "Active travel time: {result}.",
                        )
                    ),
                ),
            ),
            cases=motion_cases,
        ),
        Task(
            id="estimate_trip_average_speed",
            traces=(
                (
                    User(
                        (
                            "A trip covers {distance_km} km in {duration} minutes. What is the average speed in km/h to one decimal place?",
                            "Use the full {duration}-minute elapsed time and {distance_km} km traveled to calculate mean speed in km/h. Round to one decimal place.",
                        )
                    ),
                    Call("estimate_trip_average_speed"),
                    Assistant(
                        ("The average speed was {result}.", "Trip average: {result}.")
                    ),
                ),
            ),
            cases=speed_cases,
        ),
    ),
)


SIMULATIONS = {
    "travel_trip_duration_minutes": (prepare, resolve),
    "count_calendar_date_changes": (prepare, resolve_count_calendar_date_changes),
    "format_trip_timestamps": (prepare, resolve_format_trip_timestamps),
    "calculate_active_motion_minutes": (
        prepare,
        resolve_calculate_active_motion_minutes,
    ),
    "estimate_trip_average_speed": (prepare, resolve_estimate_trip_average_speed),
}
