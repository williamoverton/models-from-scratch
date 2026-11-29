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
            "plant": rng.choice(("fern", "cactus", "tomato")),
            "count": str(rng.randrange(1, 101)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


WATERING_INTERVALS = {"fern": 3, "cactus": 14, "tomato": 2}
PLANTER_DRAINAGE = {
    "P-14": "slow",
    "P-23": "free-draining",
    "P-39": "moderate",
    "P-46": "sealed",
}


def cases_watering_interval(rng, count):
    for _ in range(count):
        yield {"plant": rng.choice(tuple(WATERING_INTERVALS))}


def resolve_watering_interval(plant):
    return f"{WATERING_INTERVALS[plant]} days"


def cases_mulch_volume(rng, count):
    for _ in range(count):
        yield {
            "bed_area": str(rng.randint(1, 30)),
            "mulch_depth": str(rng.randint(2, 10)),
        }


def resolve_mulch_volume(bed_area, mulch_depth):
    return f"{int(bed_area) * int(mulch_depth) * 10} L"


def cases_planter_drainage(rng, count):
    for _ in range(count):
        yield {"planter_id": rng.choice(tuple(PLANTER_DRAINAGE))}


def resolve_planter_drainage(planter_id):
    return PLANTER_DRAINAGE[planter_id]


def cases_tray_cells(rng, count):
    for _ in range(count):
        yield {
            "tray_count": str(rng.randint(1, 30)),
            "cells_per_tray": str(rng.choice((6, 12, 24, 36, 72))),
        }


def resolve_tray_cells(tray_count, cells_per_tray):
    return f"{int(tray_count) * int(cells_per_tray)} cells"


SCHEMA = Schema(
    id="garden_water",
    tools=(
        Tool(
            id="garden_water",
            names=(
                "garden_water",
                "watering_amount",
                "calculate_sample_plant_water",
                "estimate_batch_watering",
                "compute_sample_water_litres",
                "plant_water_requirement",
                "sample_watering_quantity",
                "get_plant_water_amount",
                "calculate_garden_water_litres",
                "estimate_plant_batch_water",
            ),
            descriptions=(
                "Calculate litres of water for identical plants using fixed sample per-plant amounts.",
                "Estimate water needed for a batch of plants from sample amounts.",
                "Compute sample water litres for a count of one plant type.",
                "Calculate a batch’s water requirement using the sample amount for its plant type.",
                "Return sample watering litres for the given plant type and count.",
                "Find the water needed for identical plants using fixed sample quantities.",
                "Estimate litres for a plant batch using the sample per-plant amount.",
                "Compute the sample watering quantity from plant type and count.",
                "Determine sample water litres by multiplying a plant count by its fixed per-plant amount.",
                "Get the sample amount of water in litres for the specified number of plants.",
            ),
            parameters=(
                Parameter(names=("plant", "plant_type")),
                Parameter(names=("count", "plant_count")),
            ),
        ),
        Tool(
            id="lookup_plant_watering_interval",
            names=("lookup_plant_watering_interval",),
            descriptions=(
                "Return the suggested number of days between waterings for a plant type.",
            ),
            parameters=(Parameter(("plant",)),),
        ),
        Tool(
            id="estimate_bed_mulch_volume",
            names=("estimate_bed_mulch_volume",),
            descriptions=("Estimate litres of mulch from bed area and layer depth.",),
            parameters=(
                Parameter(("bed_area",)),
                Parameter(("mulch_depth",)),
            ),
        ),
        Tool(
            id="read_planter_drainage_class",
            names=("read_planter_drainage_class",),
            descriptions=("Look up the recorded drainage class for a planter.",),
            parameters=(Parameter(("planter_id",)),),
        ),
        Tool(
            id="count_plants_per_seed_tray",
            names=("count_plants_per_seed_tray",),
            descriptions=("Count the planting cells in a set of trays.",),
            parameters=(
                Parameter(("tray_count",)),
                Parameter(("cells_per_tray",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="water",
            traces=(
                (
                    User(
                        (
                            "How many litres of water do {count} {plant} plants need using the sample amounts?",
                            "Estimate water for {count} {plant} plants from the sample amounts.",
                            "Calculate sample water needs in litres for {count} {plant} plants.",
                            "Using sample per-plant amounts, how many litres do {count} {plant} plants require?",
                            "For a batch of {count} {plant} plants, find the sample watering quantity in litres.",
                            "Estimate litres needed to water {count} {plant} plants using the sample amounts.",
                            "What is the sample total water requirement in litres for {count} plants of type {plant}?",
                            "A batch contains {count} {plant} plants; compute its water in litres from sample amounts.",
                            "Determine the litres of sample water for {count} identical {plant} plants.",
                            "Using the sample watering rates, express the water for {count} {plant} plants in litres.",
                            "How much water in litres would {count} {plant} plants need under the sample amounts?",
                            "Find the total sample watering litres for a group of {count} {plant} plants.",
                        )
                    ),
                    Call("garden_water"),
                    Assistant(
                        ("They need {result} litres.", "Use {result} litres of water.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="watering_interval",
            traces=(
                (
                    User(
                        (
                            "How many days does the sample garden schedule leave between waterings for {plant}?",
                            "For {plant}, read the watering interval in the sample schedule, not the water volume.",
                        )
                    ),
                    Call("lookup_plant_watering_interval"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_watering_interval,
        ),
        Task(
            id="mulch_volume",
            traces=(
                (
                    User(
                        (
                            "How many litres of mulch will cover a {bed_area} m² bed to {mulch_depth} cm deep?",
                            "For a {mulch_depth} cm mulch layer across {bed_area} square metres, estimate the volume in litres.",
                        )
                    ),
                    Call("estimate_bed_mulch_volume"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_mulch_volume,
        ),
        Task(
            id="planter_drainage",
            traces=(
                (
                    User(
                        (
                            "What drainage class is recorded for sample planter {planter_id}?",
                            "Look up how planter {planter_id} is classified for drainage in the sample garden records.",
                        )
                    ),
                    Call("read_planter_drainage_class"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_planter_drainage,
        ),
        Task(
            id="tray_cells",
            traces=(
                (
                    User(
                        (
                            "How many planting cells are in {tray_count} trays with {cells_per_tray} cells each?",
                            "There are {tray_count} seed trays at {cells_per_tray} cells apiece. Find the combined capacity.",
                        )
                    ),
                    Call("count_plants_per_seed_tray"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_tray_cells,
        ),
    ),
)


def resolve(plant, count):
    millilitres = {"fern": 250, "cactus": 100, "tomato": 500}[plant] * int(count)
    return f"{millilitres // 1000}.{millilitres % 1000:03d}"


SIMULATIONS = {
    "garden_water": (prepare, resolve),
    "lookup_plant_watering_interval": (direct_case, resolve_watering_interval),
    "estimate_bed_mulch_volume": (direct_case, resolve_mulch_volume),
    "read_planter_drainage_class": (direct_case, resolve_planter_drainage),
    "count_plants_per_seed_tray": (direct_case, resolve_tray_cells),
}
