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
        readings = [rng.randint(1, 100) for _ in range(3)]
        yield {"readings": ", ".join(map(str, readings))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(readings):
    values = [Decimal(value) for value in readings.split(", ")]
    return f"{sum(values) / len(values):.2f} mg"


def resolve_reading_span(readings):
    values = [Decimal(value) for value in readings.split(", ")]
    return f"{max(values) - min(values)} mg"


def resolve_median_reading(readings):
    values = sorted(Decimal(value) for value in readings.split(", "))
    return f"{values[len(values) // 2]} mg"


def cases_reading_count(rng, count):
    for _ in range(count):
        pool = rng.sample(range(1, 101), 3)
        yield {"readings": ", ".join(map(str, rng.choices(pool, k=rng.randint(4, 9))))}


def resolve_reading_count(readings):
    return str(len(readings.split(", ")))


def cases_single_rounding(rng, count):
    for _ in range(count):
        yield {
            "reading": f"{Decimal(rng.randint(1, 40000)) / 1000:.3f}",
            "decimal_places": str(rng.randrange(3)),
        }


def resolve_single_rounding(reading, decimal_places):
    return f"{Decimal(reading):.{int(decimal_places)}f} mg"


SCHEMA = Schema(
    id="lab_measurement_mean",
    tools=(
        Tool(
            id="lab_measurement_mean",
            names=(
                "calculate_measurement_mean",
                "average_lab_readings",
                "compute_mean_measurement",
                "calculate_average_reading",
                "compute_lab_reading_mean",
                "find_arithmetic_mean_mg",
                "average_measurements_mg",
                "calculate_mean_lab_measurement",
                "compute_average_mg_readings",
                "find_mean_of_measurements",
            ),
            descriptions=(
                "Calculate the arithmetic mean of comma-separated mg readings, rounded to two decimals using half-even.",
                "Average mg readings and round to two decimal places using half-even.",
                "Compute the arithmetic mean of the supplied mg measurements and round half-even to two decimal places.",
                "Find the average of comma-separated milligram readings, reported to two decimals with half-even rounding.",
                "Calculate the mean measurement in mg with two-decimal half-even rounding.",
                "Average the provided laboratory readings in mg using half-even rounding to two places.",
                "Return the arithmetic average of the measurements in mg, rounded half-even to two decimals.",
                "Compute the mean of the comma-separated mg values and format it to two decimal places using half-even.",
                "Determine the average mg reading with half-even rounding to two decimal places.",
                "Calculate a two-decimal arithmetic mean in mg from the supplied readings, rounding half-even.",
            ),
            parameters=(Parameter(names=("readings", "measurements")),),
        ),
        Tool(
            id="median_lab_reading",
            names=("median_lab_reading",),
            descriptions=("Return the middle value of the sorted measurement series.",),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="measurement_span",
            names=("measurement_span",),
            descriptions=(
                "Calculate the difference between the maximum and minimum reading.",
            ),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="count_repeat_measurements",
            names=("count_repeat_measurements",),
            descriptions=("Count measurement entries including replicates.",),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="round_single_reading",
            names=("round_single_reading",),
            descriptions=("Round one instrument reading to its reporting precision.",),
            parameters=(Parameter(("reading",)), Parameter(("decimal_places",))),
        ),
    ),
    tasks=(
        Task(
            id="mean",
            traces=(
                (
                    User(
                        (
                            "Measurements in mg: {readings}. Calculate their arithmetic mean in mg, rounded to two decimal places using half-even.",
                            "Average these mg measurements: {readings}. Report mg to two decimal places, rounding half-even.",
                            "Find the arithmetic average of {readings} mg and express it in mg to two decimal places, using half-even rounding.",
                            "For the mg readings {readings}, what is the mean in mg rounded half-even to two decimals?",
                            "Take the arithmetic mean of these measurements in mg: {readings}. Round half-even and report two decimal places in mg.",
                            "The measurements are {readings} mg. Give their average in mg, rounded to two decimal places by the half-even rule.",
                            "Compute the mean in mg of {readings}, treating the values as mg and rounding half-even to two decimal places.",
                            "What is the two-decimal, half-even-rounded arithmetic mean in mg for these mg measurements: {readings}?",
                            "Average the readings {readings} in mg; express the result in mg with two decimal places and half-even rounding.",
                            "Use half-even rounding to two decimal places for the arithmetic mean of {readings} mg, and report it in mg.",
                            "Calculate the mg average for measurements {readings} mg, rounding the result half-even to two decimal places.",
                            "For readings {readings} measured in mg, return their arithmetic mean in mg to two decimals using half-even rounding.",
                        )
                    ),
                    Call("lab_measurement_mean"),
                    Assistant(("Mean: {result}.", "The mean is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="reading_span",
            traces=(
                (
                    User(
                        (
                            "For these readings in mg, how far apart are the highest and lowest values? {readings}.",
                            "Calculate the range of measurements {readings} mg by subtracting the minimum from the maximum.",
                        )
                    ),
                    Call("measurement_span"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="median_reading",
            traces=(
                (
                    User(
                        (
                            "What is the middle value after sorting these mg readings? {readings}.",
                            "Give the median in mg, not the mean: {readings}.",
                        )
                    ),
                    Call("median_lab_reading"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="reading_count",
            traces=(
                (
                    User(
                        (
                            "How many entries are in this measurement log? {readings}. Count equal readings as separate entries.",
                            "Tally the measurements in {readings}, including every replicate.",
                        )
                    ),
                    Call("count_repeat_measurements"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_reading_count,
        ),
        Task(
            id="single_rounding",
            traces=(
                (
                    User(
                        (
                            "Round the single reading {reading} mg to {decimal_places} decimal places using half-even rounding.",
                            "Report {reading} mg to {decimal_places} decimal places; if exactly halfway, round to the even last digit.",
                        )
                    ),
                    Call("round_single_reading"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_single_rounding,
        ),
    ),
)


SIMULATIONS = {
    "lab_measurement_mean": (prepare, resolve),
    "measurement_span": (direct_case, resolve_reading_span),
    "median_lab_reading": (direct_case, resolve_median_reading),
    "count_repeat_measurements": (direct_case, resolve_reading_count),
    "round_single_reading": (direct_case, resolve_single_rounding),
}
