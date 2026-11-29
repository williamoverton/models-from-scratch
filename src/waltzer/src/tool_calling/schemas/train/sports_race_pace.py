from decimal import Decimal, ROUND_HALF_UP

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
            "minutes": str(rng.randint(15, 180)),
            "kilometers": str(rng.choice((3, 5, 8, 10, 15, 20))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(minutes, kilometers):
    pace = (Decimal(minutes) / Decimal(kilometers)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"{pace:.2f}"


def finish_cases(rng, count):
    for _ in range(count):
        yield {
            "pace_minutes_per_km": f"{rng.randrange(350, 801, 5) / 100:.2f}",
            "kilometers": rng.choice(("5", "10", "15", "21.1", "42.195")),
        }


def race_distance_cases(rng, count):
    for _ in range(count):
        yield {"kilometers": str(rng.randrange(1, 101))}


def race_elapsed_cases(rng, count):
    for _ in range(count):
        yield {"minutes": str(rng.randrange(15, 420))}


def resolve_race_speed(minutes, kilometers):
    speed = (Decimal(kilometers) * 60 / Decimal(minutes)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"{speed:.2f} km/h"


def resolve_finish_time(pace_minutes_per_km, kilometers):
    elapsed = (Decimal(pace_minutes_per_km) * Decimal(kilometers)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"{elapsed:.2f} minutes"


def resolve_race_miles(kilometers):
    distance = (Decimal(kilometers) / Decimal("1.609344")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"{distance:.2f} mi"


def resolve_elapsed_race_time(minutes):
    hours, remainder = divmod(int(minutes), 60)
    return f"{hours} h {remainder} min"


SCHEMA = Schema(
    id="sports_race_pace",
    tools=(
        Tool(
            id="sports_race_pace",
            names=(
                "calculate_race_pace",
                "compute_minutes_per_kilometer",
                "calculate_minutes_per_kilometer",
                "compute_race_pace",
                "calculate_average_pace",
                "compute_average_pace",
                "derive_race_pace",
                "determine_running_pace",
                "calculate_pace_per_kilometer",
                "compute_kilometer_pace",
            ),
            descriptions=(
                "Divide race minutes by kilometers and round half up to two decimals.",
                "Compute average pace in minutes per kilometer to two decimals, rounding half up.",
                "Calculate minutes per kilometer from elapsed minutes and distance, rounded half up to two decimals.",
                "Find average race pace by dividing minutes by kilometers and rounding half up to two decimal places.",
                "Return elapsed minutes per kilometer, rounded half up to two decimal places.",
                "Determine running pace as minutes divided by kilometers, with half-up rounding to two decimals.",
                "Compute the average minutes needed for each kilometer, rounded half up to two decimals.",
                "Derive pace from race time and distance in minutes per kilometer, rounding half up to two decimals.",
                "Calculate the per-kilometer pace using minutes and kilometers, rounded half up to two decimals.",
                "Divide elapsed minutes by distance in kilometers and return the pace to two decimals with half-up rounding.",
            ),
            parameters=(
                Parameter(names=("minutes", "elapsed_minutes")),
                Parameter(names=("kilometers", "distance_km")),
            ),
        ),
        Tool(
            id="calculate_average_race_speed",
            names=("calculate_average_race_speed",),
            descriptions=(
                "Return average speed in kilometers per hour from elapsed minutes and distance.",
            ),
            parameters=(Parameter(("minutes",)), Parameter(("kilometers",))),
        ),
        Tool(
            id="estimate_runner_finish_time",
            names=("estimate_runner_finish_time",),
            descriptions=(
                "Project finish time from a planned pace and the race distance.",
            ),
            parameters=(
                Parameter(("pace_minutes_per_km",)),
                Parameter(("kilometers",)),
            ),
        ),
        Tool(
            id="convert_race_distance_to_miles",
            names=("convert_race_distance_to_miles",),
            descriptions=("Convert race distance from kilometers to miles.",),
            parameters=(Parameter(("kilometers",)),),
        ),
        Tool(
            id="format_elapsed_race_time",
            names=("format_elapsed_race_time",),
            descriptions=("Format total elapsed minutes as hours and minutes.",),
            parameters=(Parameter(("minutes",)),),
        ),
    ),
    tasks=(
        Task(
            id="pace",
            traces=(
                (
                    User(
                        (
                            "A runner covers {kilometers} km in {minutes} minutes. Calculate average minutes per km, rounded to two decimals with halves rounded up.",
                            "What is the average pace in minutes per km for {kilometers} km run in {minutes} minutes? Round to two decimals, half up.",
                            "For a {minutes}-minute race over {kilometers} km, work out minutes per kilometer to two decimal places using half-up rounding.",
                            "A race took {minutes} minutes over {kilometers} kilometers. Give the average minutes per kilometer rounded half up to two decimals.",
                            "Divide {minutes} minutes by {kilometers} km to find average pace; round half up to two decimal places.",
                            "Find the runner's pace in minutes per km: distance {kilometers} km, time {minutes} minutes. Use two decimals and round halves up.",
                            "How many minutes per kilometer was the average over {kilometers} km in {minutes} minutes? Round to two decimals, with halves up.",
                            "Please calculate the two-decimal average pace in min/km for {minutes} minutes and {kilometers} km, using half-up rounding.",
                            "With an elapsed time of {minutes} minutes for {kilometers} km, determine average minutes per km, rounding half up to two decimals.",
                            "The runner finishes {kilometers} km in {minutes} minutes. Express the average pace as minutes per km to two decimal places, halves rounded up.",
                            "Calculate min/km for a {kilometers} km run taking {minutes} minutes; round the result to two decimals using half-up rounding.",
                        )
                    ),
                    Call("sports_race_pace"),
                    Assistant(("Average pace is {result} minutes per km.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_average_race_speed",
            traces=(
                (
                    User(
                        (
                            "A runner covered {kilometers} km in {minutes} minutes. What was the average speed in km/h, rounded half up to two decimals?",
                            "Express the speed for a {kilometers} km race completed in {minutes} minutes in kilometers per hour, to two decimals with halves rounded up.",
                        )
                    ),
                    Call("calculate_average_race_speed"),
                    Assistant(
                        ("Average speed: {result}.", "The runner averaged {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="estimate_runner_finish_time",
            traces=(
                (
                    User(
                        (
                            "If I maintain {pace_minutes_per_km} minutes per km over {kilometers} km, how long should the race take? Give decimal minutes rounded half up to two places.",
                            "Project the elapsed finish time for {kilometers} km at a planned pace of {pace_minutes_per_km} min/km. Round the minutes half up to two decimals.",
                        )
                    ),
                    Call("estimate_runner_finish_time"),
                    Assistant(
                        (
                            "Projected finish time: {result}.",
                            "At that pace, the race should take {result}.",
                        )
                    ),
                ),
            ),
            cases=finish_cases,
        ),
        Task(
            id="convert_race_distance_to_miles",
            traces=(
                (
                    User(
                        (
                            "How many miles is a {kilometers} km race? Round to two decimal places.",
                            "Express the {kilometers} kilometer race distance in miles, to two decimals.",
                        )
                    ),
                    Call("convert_race_distance_to_miles"),
                    Assistant(
                        ("Race distance: {result}.", "The course is {result} long.")
                    ),
                ),
            ),
            cases=race_distance_cases,
        ),
        Task(
            id="format_elapsed_race_time",
            traces=(
                (
                    User(
                        (
                            "The race clock recorded {minutes} total minutes. Rewrite that as whole hours and remaining minutes.",
                            "Break {minutes} race minutes into hours and minutes without converting to a pace.",
                        )
                    ),
                    Call("format_elapsed_race_time"),
                    Assistant(("Elapsed: {result}.", "The race lasted {result}.")),
                ),
            ),
            cases=race_elapsed_cases,
        ),
    ),
)


SIMULATIONS = {
    "sports_race_pace": (prepare, resolve),
    "calculate_average_race_speed": (direct_case, resolve_race_speed),
    "estimate_runner_finish_time": (direct_case, resolve_finish_time),
    "convert_race_distance_to_miles": (direct_case, resolve_race_miles),
    "format_elapsed_race_time": (direct_case, resolve_elapsed_race_time),
}
