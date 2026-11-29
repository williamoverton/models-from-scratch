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
        a, b, c = (rng.randint(0, 40) for _ in range(3))
        yield {"a": a, "b": b, "c": c}


def prepare(*, task_id, case):
    return Decision(
        fields=case, arguments={key: str(value) for key, value in case.items()}
    )


def resolve(a, b, c):
    return f"{int(a) + int(b) + int(c)} mm"


_GAUGES = {
    "RG-12": "Millwick allotments",
    "RG-27": "Greybend park shelter",
    "RG-34": "Northmere visitor centre",
    "RG-58": "Foxwell orchard",
}


def _daily_cases(rng, count):
    for _ in range(count):
        daily = [
            str(rng.choice((0, rng.randint(1, 80)))) for _ in range(rng.randint(3, 7))
        ]
        yield {"daily_mm": ", ".join(daily)}


def _gauge_cases(rng, count):
    for _ in range(count):
        yield {"station_id": rng.choice(tuple(_GAUGES))}


def _inch_cases(rng, count):
    for _ in range(count):
        yield {"rain_mm": f"{rng.randrange(0, 1501) / 10:.1f}"}


def _count_wet_days(daily_mm):
    return f"{sum(int(amount) > 0 for amount in daily_mm.split(', '))} days"


def _get_rain_gauge_location(station_id):
    return _GAUGES[station_id]


def _find_wettest_reading(daily_mm):
    return f"{max(map(int, daily_mm.split(', ')))} mm"


def _convert_daily_rain_to_inches(rain_mm):
    return f"{float(rain_mm) / 25.4:.2f} inches"


SCHEMA = Schema(
    id="environment_rainfall_total",
    tools=(
        Tool(
            id="environment_rainfall_total",
            names=(
                "sum_rainfall",
                "calculate_rainfall_total",
                "add_daily_rainfall",
                "total_three_rain_readings",
                "sum_daily_precipitation",
                "compute_rainfall_sum",
                "add_three_rainfall_amounts",
                "calculate_three_day_rainfall",
                "aggregate_daily_rainfall",
                "find_total_rainfall",
            ),
            descriptions=(
                "Add three rainfall readings in millimeters.",
                "Calculate total rainfall from three daily readings.",
                "Sum three daily rainfall amounts in mm.",
                "Compute the combined rainfall of three days.",
                "Add the supplied three precipitation readings.",
                "Find total rainfall in millimeters from three values.",
                "Combine three daily rain measurements by addition.",
                "Calculate the sum of three rainfall amounts.",
                "Total the provided daily rainfall readings.",
                "Determine the three-day rainfall total in mm.",
            ),
            parameters=(
                Parameter(names=("a", "day_one")),
                Parameter(names=("b", "day_two")),
                Parameter(names=("c", "day_three")),
            ),
        ),
        Tool(
            id="count_wet_days",
            names=("count_wet_days",),
            descriptions=("Count days with a nonzero rainfall reading.",),
            parameters=(Parameter(("daily_mm",)),),
        ),
        Tool(
            id="get_rain_gauge_location",
            names=("get_rain_gauge_location",),
            descriptions=("Look up the location of a rain gauge.",),
            parameters=(Parameter(("station_id",)),),
        ),
        Tool(
            id="find_wettest_reading",
            names=("find_wettest_reading",),
            descriptions=("Return the largest daily rainfall amount.",),
            parameters=(Parameter(("daily_mm",)),),
        ),
        Tool(
            id="convert_daily_rain_to_inches",
            names=("convert_daily_rain_to_inches",),
            descriptions=("Convert one daily rainfall reading to inches.",),
            parameters=(Parameter(("rain_mm",)),),
        ),
    ),
    tasks=(
        Task(
            id="total",
            traces=(
                (
                    User(
                        (
                            "Rainfall over three days was {a}, {b}, and {c} mm. Add the readings.",
                            "Calculate total rainfall in mm from daily amounts {a}, {b}, and {c}.",
                            "What is the combined rainfall in mm for days with {a}, {b}, and {c} mm?",
                            "Add three daily rain measurements: {a} mm, {b} mm, and {c} mm.",
                            "A rain gauge recorded {a}, {b}, and {c} mm on three days. What is the total?",
                            "Find the three-day rainfall total in millimeters given {a}, {b}, and {c}.",
                            "Sum the daily precipitation readings of {a}, {b}, and {c} mm.",
                            "How many millimeters of rain fell altogether if the daily amounts were {a}, {b}, and {c}?",
                            "Combine rainfall of {a} mm, {b} mm, and {c} mm into a total.",
                            "The three daily rainfall figures are {a}, {b}, and {c} mm. Calculate their sum.",
                            "Report total rainfall in mm across three days with readings {a}, {b}, and {c}.",
                            "What do {a} mm, {b} mm, and {c} mm of daily rainfall add up to?",
                        )
                    ),
                    Call("environment_rainfall_total"),
                    Assistant(("Total: {result}.", "{result} total.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="count_wet_days",
            traces=(
                (
                    User(
                        (
                            "Daily rainfall in mm: {daily_mm}. On how many days did any rain fall?",
                            "Given the daily millimeter readings {daily_mm}, tally the days with measurable rain.",
                        )
                    ),
                    Call("count_wet_days"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_daily_cases,
        ),
        Task(
            id="get_rain_gauge_location",
            traces=(
                (
                    User(
                        (
                            "Where is gauge {station_id} installed in the sample directory?",
                            "Give the site name for rain station {station_id} in the demo network.",
                        )
                    ),
                    Call("get_rain_gauge_location"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_gauge_cases,
        ),
        Task(
            id="find_wettest_reading",
            traces=(
                (
                    User(
                        (
                            "Daily precipitation in mm: {daily_mm}. How much fell on the rainiest day?",
                            "From {daily_mm} mm, report the highest single-day amount.",
                        )
                    ),
                    Call("find_wettest_reading"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_daily_cases,
        ),
        Task(
            id="convert_daily_rain_to_inches",
            traces=(
                (
                    User(
                        (
                            "The gauge logged {rain_mm} millimeters today. Give the equivalent in inches to two decimal places.",
                            "Express one day’s {rain_mm} mm of rain in inches, rounded to the nearest hundredth.",
                        )
                    ),
                    Call("convert_daily_rain_to_inches"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_inch_cases,
        ),
    ),
)


SIMULATIONS = {
    "environment_rainfall_total": (prepare, resolve),
    "count_wet_days": (direct_case, _count_wet_days),
    "get_rain_gauge_location": (direct_case, _get_rain_gauge_location),
    "find_wettest_reading": (direct_case, _find_wettest_reading),
    "convert_daily_rain_to_inches": (direct_case, _convert_daily_rain_to_inches),
}
