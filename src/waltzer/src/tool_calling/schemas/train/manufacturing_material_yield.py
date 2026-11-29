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
        material = rng.randint(5, 50) * 10
        rate = rng.choice((50, 60, 70, 80, 90))
        yield {"material": str(material), "rate": str(rate)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(material, rate):
    return str(int(material) * int(rate) // 100)


MATERIAL_COSTS = {"P-10": "$1.35", "P-20": "$2.40", "P-40": "$1.95", "P-60": "$3.10"}


def scrap_cases(rng, count):
    for case in cases(rng, count):
        yield {"input_kg": case["material"], "yield_percent": case["rate"]}


def resolve_scrap(input_kg, yield_percent):
    return f"{(Decimal(input_kg) * (100 - Decimal(yield_percent)) / 100).normalize():f}"


def observed_yield_cases(rng, count):
    for _ in range(count):
        input_kg = rng.randint(20, 300)
        yield {
            "input_kg": str(input_kg),
            "output_kg": str(rng.randint(input_kg // 2, input_kg)),
        }


def resolve_observed_yield(input_kg, output_kg):
    return f"{100 * Decimal(output_kg) / Decimal(input_kg):.1f}%"


def unit_cost_cases(rng, count):
    for _ in range(count):
        yield {"material_grade": rng.choice(tuple(MATERIAL_COSTS))}


def resolve_unit_cost(material_grade):
    return MATERIAL_COSTS[material_grade]


def tare_cases(rng, count):
    for _ in range(count):
        yield {
            "bin_count": str(rng.randint(1, 24)),
            "tare_kg": rng.choice(("0.75", "1.25", "1.50", "2.40", "3.00")),
        }


def resolve_tare(bin_count, tare_kg):
    return f"{(int(bin_count) * Decimal(tare_kg)).normalize():f}"


SCHEMA = Schema(
    id="manufacturing_material_yield",
    tools=(
        Tool(
            id="manufacturing_material_yield",
            names=(
                "calculate_material_yield",
                "compute_usable_material",
                "calculate_usable_yield",
                "estimate_retained_material",
                "compute_material_output",
                "calculate_yield_quantity",
                "determine_usable_output",
                "compute_retained_quantity",
                "calculate_process_yield",
                "find_usable_material_quantity",
            ),
            descriptions=(
                "Calculate usable material from input quantity and yield percentage.",
                "Multiply input material by the yield rate.",
                "Compute the retained quantity from material input and percentage yield.",
                "Determine usable output for a given input amount and yield percent.",
                "Calculate material remaining after applying a process yield rate.",
                "Find the usable material quantity by applying the percentage to the input.",
                "Compute output material from the specified input units and yield percentage.",
                "Apply the yield rate to an input quantity to find usable material.",
                "Determine how much input material is retained at the given yield percentage.",
                "Calculate the usable quantity produced from material input at a stated yield.",
            ),
            parameters=(
                Parameter(names=("material", "input_units")),
                Parameter(names=("rate", "yield_percent")),
            ),
        ),
        Tool(
            id="compute_material_scrap",
            names=("compute_material_scrap",),
            descriptions=(
                "Report discarded material in kg, rather than retained output.",
            ),
            parameters=(Parameter(("input_kg",)), Parameter(("yield_percent",))),
        ),
        Tool(
            id="read_material_unit_cost",
            names=("read_material_unit_cost",),
            descriptions=(
                "Retrieve the current cost per kilogram for a feedstock grade.",
            ),
            parameters=(Parameter(("material_grade",)),),
        ),
        Tool(
            id="calculate_observed_yield_percent",
            names=("calculate_observed_yield_percent",),
            descriptions=(
                "Derive a measured yield percentage from weighed input and output.",
            ),
            parameters=(Parameter(("input_kg",)), Parameter(("output_kg",))),
        ),
        Tool(
            id="estimate_packaging_tare",
            names=("estimate_packaging_tare",),
            descriptions=(
                "Calculate the combined empty weight of the bins used for output.",
            ),
            parameters=(Parameter(("bin_count",)), Parameter(("tare_kg",))),
        ),
    ),
    tasks=(
        Task(
            id="yield",
            traces=(
                (
                    User(
                        (
                            "A process retains {rate}% of {material} kg of input material. How many kg are usable?",
                            "Calculate usable output in kg from {material} kg input at {rate}% yield.",
                            "How much usable material remains from {material} kg at a yield of {rate}%?",
                            "For an input of {material} kg, find the output in kg when the process retains {rate}%.",
                            "Apply a {rate}% yield to {material} kg of material. What is the usable quantity?",
                            "A manufacturing run starts with {material} kg and yields {rate}%. How many kilograms are usable?",
                            "What is the retained mass in kg if {rate}% of the {material} kg input is usable?",
                            "Compute the usable kg produced from {material} kg of input with a {rate}% yield.",
                            "Of {material} kg entering a process, {rate}% is retained. Give the usable amount in kg.",
                            "Please work out the material yield in kg for {material} kg input and a {rate}% retention rate.",
                            "At {rate}% process yield, how many kg of {material} kg input remain usable?",
                            "Find the kilograms of usable output when {material} kg is processed at {rate}% yield.",
                        )
                    ),
                    Call("manufacturing_material_yield"),
                    Assistant(("{result} kg.", "Usable material: {result} kg.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="scrap",
            traces=(
                (
                    User(
                        (
                            "We fed in {input_kg} kg and retained {yield_percent}%. How many kilograms went to scrap?",
                            "A run had {input_kg} kg of feedstock and a usable yield of {yield_percent}%. Give the discarded mass only.",
                        )
                    ),
                    Call("compute_material_scrap"),
                    Assistant(
                        ("Scrap mass: {result} kg.", "The run discarded {result} kg.")
                    ),
                ),
            ),
            cases=scrap_cases,
        ),
        Task(
            id="observed_yield",
            traces=(
                (
                    User(
                        (
                            "We weighed {input_kg} kg going in and {output_kg} kg of usable product coming out. What yield percentage did we observe, to one decimal place?",
                            "Express {output_kg} kg of usable output as a percentage of {input_kg} kg of input, rounded to one decimal.",
                        )
                    ),
                    Call("calculate_observed_yield_percent"),
                    Assistant(
                        (
                            "Measured yield: {result}.",
                            "The observed yield was {result}.",
                        )
                    ),
                ),
            ),
            cases=observed_yield_cases,
        ),
        Task(
            id="unit_cost",
            traces=(
                (
                    User(
                        (
                            "What is the sample price per kilogram for feedstock grade {material_grade}?",
                            "Read the per-kg catalog cost of grade {material_grade}, without pricing an entire run.",
                        )
                    ),
                    Call("read_material_unit_cost"),
                    Assistant(
                        (
                            "Grade cost: {result} per kg.",
                            "The sample price is {result}/kg.",
                        )
                    ),
                ),
            ),
            cases=unit_cost_cases,
        ),
        Task(
            id="tare",
            traces=(
                (
                    User(
                        (
                            "We use {bin_count} output bins weighing {tare_kg} kg each when empty. What is their combined empty weight?",
                            "Before loading anything, how many kilograms do {bin_count} bins of {tare_kg} kg each weigh in all?",
                        )
                    ),
                    Call("estimate_packaging_tare"),
                    Assistant(
                        (
                            "Packaging tare: {result} kg.",
                            "The empty bins weigh {result} kg altogether.",
                        )
                    ),
                ),
            ),
            cases=tare_cases,
        ),
    ),
)


SIMULATIONS = {
    "manufacturing_material_yield": (prepare, resolve),
    "compute_material_scrap": (direct_case, resolve_scrap),
    "calculate_observed_yield_percent": (direct_case, resolve_observed_yield),
    "read_material_unit_cost": (direct_case, resolve_unit_cost),
    "estimate_packaging_tare": (direct_case, resolve_tare),
}
