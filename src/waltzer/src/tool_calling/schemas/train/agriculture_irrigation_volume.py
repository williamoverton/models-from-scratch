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
        yield {"area": str(rng.randint(5, 250)), "rate": str(rng.randint(2, 20))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(area, rate):
    return str(int(area) * int(rate))


def pump_runtime_cases(rng, count):
    for _ in range(count):
        flow = rng.randint(7, 35)
        yield {
            "water_liters": str(flow * rng.randint(3, 45)),
            "liters_per_minute": str(flow),
        }


def resolve_pump_runtime(water_liters, liters_per_minute):
    from fractions import Fraction

    return str(Fraction(int(water_liters), int(liters_per_minute)))


def water_cost_cases(rng, count):
    for _ in range(count):
        yield {
            "water_liters": str(rng.randint(80, 2400)),
            "unit_price": rng.choice(("0.01", "0.025", "0.04", "0.055")),
        }


def resolve_water_cost(water_liters, unit_price):
    from decimal import Decimal, ROUND_HALF_UP

    return str(
        (Decimal(water_liters) * Decimal(unit_price)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
    )


EMITTER_LITERS_PER_HOUR = {"Drip A2": 2, "Drip B4": 4, "Jet C4": 4, "Jet D8": 8}


def emitter_flow_cases(rng, count):
    for _ in range(count):
        first, second = rng.sample(tuple(EMITTER_LITERS_PER_HOUR), 2)
        yield {"first_emitter": first, "second_emitter": second}


def resolve_emitter_flow(first_emitter, second_emitter):
    difference = (
        EMITTER_LITERS_PER_HOUR[first_emitter] - EMITTER_LITERS_PER_HOUR[second_emitter]
    )
    if not difference:
        return "tied"
    faster = first_emitter if difference > 0 else second_emitter
    return f"{faster} is higher by {abs(difference)} L/h"


SENSOR_READINGS = {
    ("SM-17", "2026-06-11"): "18.4",
    ("SM-17", "2026-06-12"): "24.1",
    ("SM-29", "2026-06-11"): "27.8",
    ("SM-29", "2026-06-12"): "25.3",
    ("SM-46", "2026-06-12"): "16.9",
}


def soil_moisture_cases(rng, count):
    for _ in range(count):
        sensor_id, reading_date = rng.choice(tuple(SENSOR_READINGS))
        yield {"sensor_id": sensor_id, "reading_date": reading_date}


def resolve_soil_moisture(sensor_id, reading_date):
    return SENSOR_READINGS[sensor_id, reading_date]


SCHEMA = Schema(
    id="agriculture_irrigation_volume",
    tools=(
        Tool(
            id="agriculture_irrigation_volume",
            names=(
                "calculate_irrigation_volume",
                "estimate_field_water",
                "compute_irrigation_liters",
                "find_field_water_volume",
                "calculate_watering_requirement",
                "derive_irrigation_water",
                "compute_area_water_product",
                "estimate_irrigation_liters",
                "determine_field_water_need",
                "calculate_field_application_volume",
            ),
            descriptions=(
                "Multiply field area in square meters by water rate in liters per square meter.",
                "Calculate total irrigation water from area and application rate.",
                "Compute liters of water as field area times application rate.",
                "Find the water volume required for the given area and rate.",
                "Determine irrigation liters from square meters and liters per square meter.",
                "Multiply the field size by its water application rate.",
                "Calculate total field watering volume in liters.",
                "Apply the per-square-meter water rate to the whole field.",
                "Derive irrigation volume by multiplying area and rate.",
                "Compute the total liters needed for an irrigation application.",
            ),
            parameters=(
                Parameter(names=("area", "area_m2")),
                Parameter(names=("rate", "liters_per_m2")),
            ),
        ),
        Tool(
            id="estimate_sprinkler_runtime",
            names=("estimate_sprinkler_runtime",),
            descriptions=(
                "Calculate watering duration from a known volume and pump flow.",
            ),
            parameters=(
                Parameter(("water_liters",)),
                Parameter(("liters_per_minute",)),
            ),
        ),
        Tool(
            id="read_field_soil_moisture",
            names=("read_field_soil_moisture",),
            descriptions=("Retrieve moisture readings from a field sensor.",),
            parameters=(
                Parameter(("sensor_id",)),
                Parameter(("reading_date",)),
            ),
        ),
        Tool(
            id="estimate_irrigation_cost",
            names=("estimate_irrigation_cost",),
            descriptions=("Price a known water volume using a metered tariff.",),
            parameters=(
                Parameter(("water_liters",)),
                Parameter(("unit_price",)),
            ),
        ),
        Tool(
            id="compare_emitter_flow_rates",
            names=("compare_emitter_flow_rates",),
            descriptions=(
                "Compare rated output from two types of irrigation emitters.",
            ),
            parameters=(
                Parameter(("first_emitter",)),
                Parameter(("second_emitter",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="volume",
            traces=(
                (
                    User(
                        (
                            "A field covers {area} square meters. Apply {rate} liters per square meter. How many liters are needed?",
                            "What volume of water in liters is required for {area} m² at {rate} L/m²?",
                            "Irrigate {area} square meters at a uniform rate of {rate} liters per square meter. Give the total water volume in liters.",
                            "How many liters will cover a field of {area} m² when each square meter receives {rate} liters?",
                            "The application rate is {rate} L/m² across {area} m². Calculate the total irrigation requirement in liters.",
                            "For a {area}-square-meter field, plan an application of {rate} liters per square meter; determine the full volume in liters.",
                            "Water is applied at {rate} liters per square meter. If the field occupies {area} square meters, what is the total number of liters?",
                            "Find the irrigation volume in liters for {area} m² of land receiving {rate} L/m².",
                            "A field needs {rate} liters on every square meter, and its area is {area} square meters. Compute the overall liters needed.",
                            "Given an area of {area} square meters and a watering rate of {rate} liters per square meter, calculate the liters required for the whole field.",
                            "Size the water supply in liters: the irrigated area is {area} m² and the intended dose is {rate} L/m².",
                            "Across all {area} square meters, apply {rate} liters to each square meter. What total irrigation volume in liters does that require?",
                        )
                    ),
                    Call("agriculture_irrigation_volume"),
                    Assistant(
                        (
                            "The field needs {result} liters.",
                            "Required water: {result} liters.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="pump_runtime",
            traces=(
                (
                    User(
                        (
                            "I need to deliver {water_liters} L with a pump rated at {liters_per_minute} L/min. How many minutes should it run?",
                            "How long does it take to deliver the planned {water_liters} liters at a steady flow of {liters_per_minute} liters per minute?",
                        )
                    ),
                    Call("estimate_sprinkler_runtime"),
                    Assistant(("Run the pump for {result} minutes.",)),
                ),
            ),
            cases=pump_runtime_cases,
        ),
        Task(
            id="water_cost",
            traces=(
                (
                    User(
                        (
                            "The meter charges ${unit_price} per litre and I used {water_liters} L to irrigate. What is the water charge?",
                            "Price just the {water_liters} liters of irrigation water at a metered tariff of ${unit_price} per liter.",
                        )
                    ),
                    Call("estimate_irrigation_cost"),
                    Assistant(("The metered charge is ${result}.",)),
                ),
            ),
            cases=water_cost_cases,
        ),
        Task(
            id="emitter_flow",
            traces=(
                (
                    User(
                        (
                            "Of emitters {first_emitter} and {second_emitter}, which has the higher rated output in the sample catalog, and by how much?",
                            "Compare the fictional ratings of {first_emitter} and {second_emitter}; tell me which flows faster or if they are tied.",
                        )
                    ),
                    Call("compare_emitter_flow_rates"),
                    Assistant(("Rated flow comparison: {result}.",)),
                ),
            ),
            cases=emitter_flow_cases,
        ),
        Task(
            id="soil_moisture",
            traces=(
                (
                    User(
                        (
                            "What moisture reading did sample field sensor {sensor_id} record on {reading_date}?",
                            "Find the volumetric soil moisture logged on {reading_date} by fictional sensor {sensor_id}.",
                        )
                    ),
                    Call("read_field_soil_moisture"),
                    Assistant(("The recorded soil moisture was {result}%.",)),
                ),
            ),
            cases=soil_moisture_cases,
        ),
    ),
)


SIMULATIONS = {
    "agriculture_irrigation_volume": (prepare, resolve),
    "estimate_sprinkler_runtime": (prepare, resolve_pump_runtime),
    "estimate_irrigation_cost": (prepare, resolve_water_cost),
    "compare_emitter_flow_rates": (prepare, resolve_emitter_flow),
    "read_field_soil_moisture": (prepare, resolve_soil_moisture),
}
