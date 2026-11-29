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
        factor = rng.choice((2, 4, 5, 10, 20))
        stock_volume = rng.randint(1, 20)
        yield {
            "stock": str(factor),
            "target": "1",
            "final_volume": str(factor * stock_volume),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(stock, target, final_volume):
    volume = Decimal(target) * Decimal(final_volume) / Decimal(stock)
    return f"{volume} mL stock and {Decimal(final_volume) - volume} mL diluent"


STOCK_LOTS = {
    "blue calibration dye": "D-417",
    "red calibration dye": "D-223",
    "green classroom dye": "D-565",
    "purple demonstration dye": "D-781",
    "yellow display dye": "D-931",
}
CONCENTRATION_UNITS = {
    "milligrams per milliliter": "mg/mL",
    "grams per liter": "g/L",
    "micrograms per liter": "µg/L",
}


def cases_concentration_label(rng, count):
    for _ in range(count):
        yield {
            "concentration": str(Decimal(rng.randint(1, 250)) / 10),
            "unit": rng.choice(tuple(CONCENTRATION_UNITS)),
        }


def resolve_concentration_label(concentration, unit):
    return f"{concentration} {CONCENTRATION_UNITS[unit]}"


def cases_stock_lot(rng, count):
    for _ in range(count):
        yield {"stock_name": rng.choice(tuple(STOCK_LOTS))}


def resolve_stock_lot(stock_name):
    return STOCK_LOTS[stock_name]


def cases_concentration_comparison(rng, count):
    for _ in range(count):
        reference = rng.randint(10, 100)
        yield {
            "concentration": str(
                Decimal(reference + rng.choice((-4, -1, 0, 1, 4))) / 10
            ),
            "reference": str(Decimal(reference) / 10),
        }


def resolve_concentration_comparison(concentration, reference):
    measured, standard = Decimal(concentration), Decimal(reference)
    if measured == standard:
        return "Equal to the reference"
    return "Below the reference" if measured < standard else "Above the reference"


def cases_vessel_fill(rng, count):
    for _ in range(count):
        capacity = rng.choice((25, 50, 100, 250, 500))
        yield {
            "fill_ml": str(capacity + rng.choice((-10, -1, 0, 1, 10))),
            "capacity_ml": str(capacity),
        }


def resolve_vessel_fill(fill_ml, capacity_ml):
    return (
        "Fits within the rated capacity"
        if int(fill_ml) <= int(capacity_ml)
        else "Exceeds the rated capacity"
    )


SCHEMA = Schema(
    id="lab_dilution_volume",
    tools=(
        Tool(
            id="lab_dilution_volume",
            names=(
                "calculate_stock_volume",
                "calculate_dilution_volume",
                "calculate_stock_and_diluent",
                "compute_dilution_volumes",
                "find_stock_and_diluent_volumes",
                "determine_dilution_volumes",
                "compute_stock_volume_for_dilution",
                "calculate_solution_dilution",
                "derive_stock_and_diluent",
                "compute_stock_and_diluent_ml",
            ),
            descriptions=(
                "Calculate stock and diluent volumes in mL using C1 V1 = C2 V2 and diluent = final volume minus stock.",
                "Find stock and diluent volumes for a dilution.",
                "Compute mL of stock from target concentration and final volume, and subtract it from final volume for diluent.",
                "Use the stock and target concentrations and final volume to calculate stock and diluent in mL.",
                "Determine the stock and diluent volumes for a requested final dilution.",
                "Apply C1 V1 = C2 V2 and return the required stock and remaining diluent in mL.",
                "Calculate the amount of stock solution and diluent needed to make the final volume.",
                "Find stock volume as target concentration times final volume divided by stock concentration, then find diluent by subtraction.",
                "Work out both solution volumes in mL for the given concentrations and final volume.",
                "Compute stock and diluent quantities for a dilution using the concentration-volume equation.",
            ),
            parameters=(
                Parameter(names=("stock", "stock_concentration")),
                Parameter(names=("target", "target_concentration")),
                Parameter(names=("final_volume", "final_volume_ml")),
            ),
        ),
        Tool(
            id="lookup_stock_lot",
            names=("lookup_stock_lot",),
            descriptions=("Return the lot code recorded for a named stock solution.",),
            parameters=(Parameter(("stock_name",)),),
        ),
        Tool(
            id="format_concentration_label",
            names=("format_concentration_label",),
            descriptions=("Format a concentration and unit for a bottle label.",),
            parameters=(Parameter(("concentration",)), Parameter(("unit",))),
        ),
        Tool(
            id="compare_concentrations",
            names=("compare_concentrations",),
            descriptions=(
                "Report whether a concentration is below, equal to, or above a reference.",
            ),
            parameters=(Parameter(("concentration",)), Parameter(("reference",))),
        ),
        Tool(
            id="check_vessel_fill_limit",
            names=("check_vessel_fill_limit",),
            descriptions=(
                "Compare a requested fill volume with a vessel's rated capacity.",
            ),
            parameters=(Parameter(("fill_ml",)), Parameter(("capacity_ml",))),
        ),
    ),
    tasks=(
        Task(
            id="volume",
            traces=(
                (
                    User(
                        (
                            "Stock concentration is {stock} mg/mL, target is {target} mg/mL, and final volume is {final_volume} mL. Using C1 V1 = C2 V2, calculate mL of stock and diluent; diluent is final volume minus stock volume.",
                            "For {final_volume} mL at {target} mg/mL from {stock} mg/mL stock, calculate stock and diluent volumes in mL using C1 V1 = C2 V2 and diluent = final volume minus stock.",
                            "Make {final_volume} mL at {target} mg/mL from {stock} mg/mL stock. Use C1 V1 = C2 V2 for stock volume and subtract it from final volume for diluent; report both in mL.",
                            "How many mL of stock and diluent are needed for {final_volume} mL at {target} mg/mL from {stock} mg/mL stock? Apply C1 V1 = C2 V2; diluent equals final volume minus stock volume.",
                            "Calculate stock and diluent in mL for a {final_volume} mL final solution at {target} mg/mL using {stock} mg/mL stock. Use C1 V1 = C2 V2 and subtract stock volume from final volume for diluent.",
                            "The stock is {stock} mg/mL, the target {target} mg/mL, and the final volume {final_volume} mL. Using C1 V1 = C2 V2, find stock mL and diluent mL, with diluent equal to final volume minus stock volume.",
                            "Use C1 V1 = C2 V2 to prepare {final_volume} mL at {target} mg/mL from stock at {stock} mg/mL. Give mL of stock and diluent, taking diluent as final volume minus stock volume.",
                            "For a dilution from {stock} mg/mL to {target} mg/mL with {final_volume} mL final volume, calculate stock and diluent mL using C1 V1 = C2 V2; diluent is final volume less stock volume.",
                            "What stock and diluent volumes in mL yield {final_volume} mL of {target} mg/mL solution from {stock} mg/mL stock? Use C1 V1 = C2 V2 and subtract stock volume from final volume for diluent.",
                            "Find the mL of {stock} mg/mL stock and mL of diluent for {final_volume} mL at {target} mg/mL. Use C1 V1 = C2 V2; diluent volume equals final volume minus stock volume.",
                            "Using stock at {stock} mg/mL, target {target} mg/mL, and final volume {final_volume} mL, work out stock and diluent mL via C1 V1 = C2 V2 and final volume minus stock volume.",
                            "Determine the mL of stock and diluent for {final_volume} mL at {target} mg/mL from {stock} mg/mL stock. Calculate stock using C1 V1 = C2 V2 and diluent as final volume minus stock volume.",
                        )
                    ),
                    Call("lab_dilution_volume"),
                    Assistant(("Use {result}.", "Required: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="concentration_label",
            traces=(
                (
                    User(
                        (
                            "A calibration dye bottle says {concentration} {unit}. Give me the concentration text with an abbreviated unit, without converting it.",
                            "Write the short label for a demonstration dye concentration of {concentration} {unit}. Keep the number unchanged.",
                        )
                    ),
                    Call("format_concentration_label"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_concentration_label,
        ),
        Task(
            id="stock_lot",
            traces=(
                (
                    User(
                        (
                            "Which lot code is recorded for {stock_name} in the sample demonstration inventory?",
                            "Read the catalog lot number for {stock_name}; I do not need volumes or concentrations.",
                        )
                    ),
                    Call("lookup_stock_lot"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_stock_lot,
        ),
        Task(
            id="concentration_comparison",
            traces=(
                (
                    User(
                        (
                            "A calibration dye reads {concentration} mg/mL against a reference of {reference} mg/mL. Is it below, equal to, or above?",
                            "Compare these demo dye concentrations in the same units: measured {concentration} mg/mL; reference {reference} mg/mL. Report only the relationship.",
                        )
                    ),
                    Call("compare_concentrations"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_concentration_comparison,
        ),
        Task(
            id="vessel_fill",
            traces=(
                (
                    User(
                        (
                            "Will {fill_ml} mL of water fit in a demonstration vessel rated for {capacity_ml} mL? An exact match fits.",
                            "Compare an intended fill of {fill_ml} mL of water to a {capacity_ml} mL vessel. Does it fit without exceeding the rating?",
                        )
                    ),
                    Call("check_vessel_fill_limit"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_vessel_fill,
        ),
    ),
)


SIMULATIONS = {
    "lab_dilution_volume": (prepare, resolve),
    "format_concentration_label": (direct_case, resolve_concentration_label),
    "lookup_stock_lot": (direct_case, resolve_stock_lot),
    "compare_concentrations": (direct_case, resolve_concentration_comparison),
    "check_vessel_fill_limit": (direct_case, resolve_vessel_fill),
}
