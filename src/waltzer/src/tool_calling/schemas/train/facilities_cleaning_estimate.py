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
        yield {"area": str(rng.randint(50, 2000)), "rate": str(rng.randint(50, 500))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(area, rate):
    hours = Decimal(area) / Decimal(rate)
    return f"{hours.quantize(Decimal('0.01'))} hours"


_CLEANING_CHECKLIST = {
    "sealed wood": "Dust mop; wipe with manufacturer-approved cleaner; dry",
    "ceramic tile": "Sweep; damp mop; dry edges",
    "rubber flooring": "Vacuum; damp mop with neutral cleaner",
    "carpet": "Vacuum; spot clean; check for residue",
}


def _covered_area_cases(rng, count):
    for _ in range(count):
        yield {
            "hourly_rate": str(rng.randint(50, 500)),
            "hours": str(Decimal(rng.randint(1, 16)) / 2),
        }


def _supply_cases(rng, count):
    for _ in range(count):
        yield {
            "area": str(rng.randint(50, 2000)),
            "cost_per_m2": f"{rng.randint(4, 125) / 100:.2f}",
        }


def _floor_area_cases(rng, count):
    for _ in range(count):
        yield {"square_metres": str(rng.randint(8, 2000))}


def _checklist_cases(rng, count):
    for _ in range(count):
        yield {"surface": rng.choice(tuple(_CLEANING_CHECKLIST))}


def _compute_cleaned_area(hourly_rate, hours):
    return f"{(Decimal(hourly_rate) * Decimal(hours)).normalize():f} m²"


def _quote_cleaning_supplies(area, cost_per_m2):
    return f"${Decimal(area) * Decimal(cost_per_m2):.2f}"


def _convert_area_to_sqft(square_metres):
    return f"{Decimal(square_metres) / Decimal('0.09290304'):.2f} sq ft"


def _read_cleaning_service_checklist(surface):
    return _CLEANING_CHECKLIST[surface]


SCHEMA = Schema(
    id="facilities_cleaning_estimate",
    tools=(
        Tool(
            id="facilities_cleaning_estimate",
            names=(
                "estimate_cleaning_time",
                "calculate_cleaning_duration",
                "compute_cleaning_hours",
                "get_cleaning_time_estimate",
                "estimate_area_cleaning_hours",
                "calculate_area_cleaning_time",
                "derive_cleaning_duration",
                "find_cleaning_hours",
                "measure_estimated_cleaning_time",
                "compute_area_cleaning_duration",
            ),
            descriptions=(
                "Estimate hours as area divided by the cleaning rate, rounded to two decimal places.",
                "Calculate cleaning duration from area and hourly cleaning rate.",
                "Divide area by the hourly cleaning rate and round hours to two decimal places using half-even rounding.",
                "Compute estimated cleaning hours from area and rate with half-even rounding to two decimals.",
                "Return the estimated duration in hours for an area at the given hourly rate.",
                "Calculate area divided by rate as hours, rounded half-even to hundredths.",
                "Estimate how long cleaning takes using area and area cleaned per hour.",
                "Find the cleaning duration by dividing the area by its hourly cleaning rate.",
                "Express the area-to-rate cleaning estimate in hours to two decimal places.",
                "Determine estimated cleaning time in hours, rounding the quotient to two decimal places.",
            ),
            parameters=(
                Parameter(names=("area", "square_metres")),
                Parameter(names=("rate", "square_metres_per_hour")),
            ),
        ),
        Tool(
            id="quote_cleaning_supplies",
            names=("quote_cleaning_supplies",),
            descriptions=(
                "Estimate supply cost for an area at a cost per square metre.",
            ),
            parameters=(
                Parameter(("area",)),
                Parameter(("cost_per_m2",)),
            ),
        ),
        Tool(
            id="convert_area_to_sqft",
            names=("convert_area_to_sqft",),
            descriptions=("Convert a floor area from square metres to square feet.",),
            parameters=(Parameter(("square_metres",)),),
        ),
        Tool(
            id="compute_cleaned_area",
            names=("compute_cleaned_area",),
            descriptions=("Find area covered in a specified number of work hours.",),
            parameters=(
                Parameter(("hourly_rate",)),
                Parameter(("hours",)),
            ),
        ),
        Tool(
            id="read_cleaning_service_checklist",
            names=("read_cleaning_service_checklist",),
            descriptions=("Retrieve cleaning tasks for a surface type.",),
            parameters=(Parameter(("surface",)),),
        ),
    ),
    tasks=(
        Task(
            id="estimate",
            traces=(
                (
                    User(
                        (
                            "Cleaning covers {area} square metres at {rate} square metres per hour. Estimate the hours needed, rounded to two decimal places using half-even rounding.",
                            "At a rate of {rate} square metres per hour, how many hours are needed for {area} square metres? Round to two decimal places using half-even rounding.",
                            "Estimate cleaning hours for {area} square metres at {rate} square metres per hour, rounding to two decimal places half-even.",
                            "How long in hours to clean {area} square metres at {rate} square metres per hour? Round to hundredths using half-even rounding.",
                            "Calculate the cleaning time for {area} square metres at an hourly rate of {rate} square metres, with half-even rounding to two decimal places.",
                            "For an area of {area} square metres and a cleaning rate of {rate} square metres per hour, estimate hours to two decimals using half-even rounding.",
                            "Divide {area} square metres by {rate} square metres per hour to estimate hours; round half-even to two decimal places.",
                            "What is the estimated duration in hours for cleaning {area} square metres at {rate} square metres per hour? Use two decimal places and half-even rounding.",
                            "A cleaner covers {rate} square metres per hour. Estimate hours for {area} square metres, rounded half-even to two decimal places.",
                            "Estimate the number of hours needed to clean {area} square metres at {rate} square metres per hour. Round half-even to hundredths.",
                            "Cleaning rate: {rate} square metres per hour; area: {area} square metres. Give the time in hours rounded to two decimals using half-even rounding.",
                            "Work out cleaning hours for {area} square metres at {rate} square metres per hour, applying half-even rounding to two decimal places.",
                        )
                    ),
                    Call("facilities_cleaning_estimate"),
                    Assistant(
                        (
                            "Estimated cleaning time: {result}.",
                            "The estimate is {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="compute_cleaned_area",
            traces=(
                (
                    User(
                        (
                            "A crew covers {hourly_rate} square metres an hour and works for {hours} hours. How much floor can it cover?",
                            "What area will be cleaned in a {hours}-hour shift at {hourly_rate} m² per hour?",
                        )
                    ),
                    Call("compute_cleaned_area"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_covered_area_cases,
        ),
        Task(
            id="quote_cleaning_supplies",
            traces=(
                (
                    User(
                        (
                            "Cleaning supplies cost ${cost_per_m2} per square metre. What is the supplies-only budget for {area} m²?",
                            "Price only the materials for a {area}-square-metre floor using a rate of ${cost_per_m2} per m².",
                        )
                    ),
                    Call("quote_cleaning_supplies"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_supply_cases,
        ),
        Task(
            id="convert_area_to_sqft",
            traces=(
                (
                    User(
                        (
                            "The floor covers {square_metres} m². Convert that to square feet to two decimal places.",
                            "Express {square_metres} square metres in square feet, rounded to the hundredth.",
                        )
                    ),
                    Call("convert_area_to_sqft"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_floor_area_cases,
        ),
        Task(
            id="read_cleaning_service_checklist",
            traces=(
                (
                    User(
                        (
                            "What tasks are listed for {surface} in the demo janitorial manual?",
                            "Give the sample cleaning steps for a {surface} floor.",
                        )
                    ),
                    Call("read_cleaning_service_checklist"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_checklist_cases,
        ),
    ),
)


SIMULATIONS = {
    "facilities_cleaning_estimate": (prepare, resolve),
    "compute_cleaned_area": (direct_case, _compute_cleaned_area),
    "quote_cleaning_supplies": (direct_case, _quote_cleaning_supplies),
    "convert_area_to_sqft": (direct_case, _convert_area_to_sqft),
    "read_cleaning_service_checklist": (direct_case, _read_cleaning_service_checklist),
}
