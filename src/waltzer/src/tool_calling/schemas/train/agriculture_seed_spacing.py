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
        yield {
            "length": str(rng.randint(100, 1200)),
            "spacing": str(rng.choice((10, 15, 20, 25, 30, 40, 50))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(length, spacing):
    return str(int(length) // int(spacing) + 1)


def row_remainder_cases(rng, count):
    for _ in range(count):
        spacing = rng.choice((10, 15, 20, 25, 30, 40, 50))
        length = spacing * rng.randint(4, 30) + rng.choice((0, rng.randrange(spacing)))
        yield {"row_length_cm": str(length), "spacing_cm": str(spacing)}


def resolve_row_remainder(row_length_cm, spacing_cm):
    return str(int(row_length_cm) % int(spacing_cm))


def packet_coverage_cases(rng, count):
    for _ in range(count):
        yield {
            "seeds_per_packet": str(rng.randint(5, 110)),
            "spacing_cm": str(rng.choice((10, 15, 20, 25, 30, 40))),
        }


def resolve_packet_coverage(seeds_per_packet, spacing_cm):
    return str((int(seeds_per_packet) - 1) * int(spacing_cm))


def germination_cases(rng, count):
    for _ in range(count):
        yield {
            "planted_seeds": str(rng.randint(20, 200)),
            "germination_percent": str(rng.randint(55, 99)),
        }


def resolve_germination(planted_seeds, germination_percent):
    return str((int(planted_seeds) * int(germination_percent) + 50) // 100)


RECOMMENDED_SPACING = {
    ("Little Gem lettuce", "direct sowing"): 15,
    ("Little Gem lettuce", "transplanting"): 20,
    ("French Breakfast radish", "direct sowing"): 4,
    ("Nantes carrots", "direct sowing"): 6,
    ("Copenhagen cabbage", "transplanting"): 45,
}


def seedling_spacing_cases(rng, count):
    for _ in range(count):
        crop_variety, growing_method = rng.choice(tuple(RECOMMENDED_SPACING))
        yield {"crop_variety": crop_variety, "growing_method": growing_method}


def resolve_seedling_spacing(crop_variety, growing_method):
    return str(RECOMMENDED_SPACING[crop_variety, growing_method])


SCHEMA = Schema(
    id="agriculture_seed_spacing",
    tools=(
        Tool(
            id="agriculture_seed_spacing",
            names=(
                "count_row_plants",
                "calculate_seed_positions",
                "count_planting_positions",
                "compute_row_plant_count",
                "find_plants_per_row",
                "calculate_row_spacing_count",
                "count_inclusive_row_positions",
                "estimate_row_plant_capacity",
                "derive_seed_position_count",
                "compute_planting_row_capacity",
            ),
            descriptions=(
                "Count planting positions starting at zero and spaced evenly through the inclusive row endpoint.",
                "Compute floor(row length / spacing) plus one for an inclusive row.",
                "Count positions at zero and each spacing interval up to the row length.",
                "Calculate how many plants fit when both row endpoints are eligible.",
                "Find the number of evenly spaced planting positions including the start.",
                "Divide row length by spacing, round down, and add the initial plant.",
                "Count row positions through the endpoint when an interval lands on it.",
                "Determine inclusive planting capacity from row length and spacing.",
                "Compute the number of positions beginning at zero and not exceeding the row length.",
                "Return the floor of length divided by spacing plus one.",
            ),
            parameters=(
                Parameter(names=("length", "row_length_cm")),
                Parameter(names=("spacing", "spacing_cm")),
            ),
        ),
        Tool(
            id="estimate_seed_packet_coverage",
            names=("estimate_seed_packet_coverage",),
            descriptions=(
                "Estimate row length covered by a packet at the chosen spacing.",
            ),
            parameters=(
                Parameter(("seeds_per_packet",)),
                Parameter(("spacing_cm",)),
            ),
        ),
        Tool(
            id="measure_planting_gap_remainder",
            names=("measure_planting_gap_remainder",),
            descriptions=(
                "Return the unused row length after the last seed position.",
            ),
            parameters=(
                Parameter(("row_length_cm",)),
                Parameter(("spacing_cm",)),
            ),
        ),
        Tool(
            id="lookup_seedling_spacing",
            names=("lookup_seedling_spacing",),
            descriptions=("Return the recommended spacing for a crop variety.",),
            parameters=(
                Parameter(("crop_variety",)),
                Parameter(("growing_method",)),
            ),
        ),
        Tool(
            id="estimate_row_germination",
            names=("estimate_row_germination",),
            descriptions=(
                "Estimate how many planted seeds will sprout given a germination rate.",
            ),
            parameters=(
                Parameter(("planted_seeds",)),
                Parameter(("germination_percent",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="count",
            traces=(
                (
                    User(
                        (
                            "A row is {length} cm long. Plant at 0 cm and every {spacing} cm after that, including the far endpoint if a position lands there. How many plants fit?",
                            "Count plants in a {length} cm row at {spacing} cm intervals: start at 0 and include any position exactly at the far end.",
                            "Starting with a plant at zero, place the rest {spacing} cm apart along {length} cm. Count every position no farther than the endpoint, including it if reached exactly.",
                            "How many planting spots lie on a {length} cm row when the first is at 0 cm and successive spots are {spacing} cm apart? Include the endpoint if an interval lands there.",
                            "A grower marks 0 cm, then advances by {spacing} cm until the next mark would pass the end of a {length} cm row. Count the marks, including one on the endpoint.",
                            "Determine the number of plants for a row of length {length} cm: begin at 0, space them {spacing} cm apart, and include a plant exactly at the far end.",
                            "With {spacing} cm between plants and {length} cm available, how many positions are there from 0 cm through the far endpoint if it coincides with a position?",
                            "Count the positions at 0, {spacing}, and subsequent {spacing} cm intervals up to {length} cm; include the far endpoint when a position lands on it.",
                            "For a {length} cm planting row, put the first seed at 0 cm and each following seed {spacing} cm later. How many seeds fit, counting an exact endpoint placement?",
                            "The row ends at {length} cm. Starting at 0 cm, place plants every {spacing} cm without going past the end; a position exactly at the end counts. Give the plant count.",
                            "Find the inclusive capacity of a {length} cm row with {spacing} cm spacing: count the initial position at zero and any position exactly at the far endpoint.",
                            "A seed can go at 0 cm and at each {spacing} cm step thereafter, including the {length} cm endpoint if reached exactly. How many positions does the row hold?",
                        )
                    ),
                    Call("agriculture_seed_spacing"),
                    Assistant(
                        ("{result} plants fit.", "The row holds {result} plants.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="row_remainder",
            traces=(
                (
                    User(
                        (
                            "A {row_length_cm} cm row has a seed at zero and then seeds every {spacing_cm} cm. How much row is left beyond the last seed?",
                            "Starting at 0 cm, place seeds at {spacing_cm} cm intervals along a {row_length_cm} cm row. Give the gap from the final seed to the end.",
                        )
                    ),
                    Call("measure_planting_gap_remainder"),
                    Assistant(("The unused tail is {result} cm.",)),
                ),
            ),
            cases=row_remainder_cases,
        ),
        Task(
            id="packet_coverage",
            traces=(
                (
                    User(
                        (
                            "A packet contains {seeds_per_packet} seeds. Planting the first at zero and the rest every {spacing_cm} cm, how far is it from the first to the last?",
                            "If I sow all {seeds_per_packet} seeds from one packet in a line at {spacing_cm} cm spacing, what is the full planted span?",
                        )
                    ),
                    Call("estimate_seed_packet_coverage"),
                    Assistant(("The packet spans {result} cm.",)),
                ),
            ),
            cases=packet_coverage_cases,
        ),
        Task(
            id="germination",
            traces=(
                (
                    User(
                        (
                            "I planted {planted_seeds} seeds with an expected germination rate of {germination_percent}%. How many should sprout, to the nearest whole seed?",
                            "Give a whole-seed estimate for a row of {planted_seeds} planted seeds at {germination_percent}% germination. Round halves up.",
                        )
                    ),
                    Call("estimate_row_germination"),
                    Assistant(("Expect about {result} seeds to sprout.",)),
                ),
            ),
            cases=germination_cases,
        ),
        Task(
            id="seedling_spacing",
            traces=(
                (
                    User(
                        (
                            "What in-row spacing does the sample grower guide recommend for {crop_variety} when grown by {growing_method}?",
                            "I am planning to grow {crop_variety} by {growing_method}. Look up the guide’s recommended distance between seedlings.",
                        )
                    ),
                    Call("lookup_seedling_spacing"),
                    Assistant(("Recommended spacing: {result} cm.",)),
                ),
            ),
            cases=seedling_spacing_cases,
        ),
    ),
)


SIMULATIONS = {
    "agriculture_seed_spacing": (prepare, resolve),
    "measure_planting_gap_remainder": (prepare, resolve_row_remainder),
    "estimate_seed_packet_coverage": (prepare, resolve_packet_coverage),
    "estimate_row_germination": (prepare, resolve_germination),
    "lookup_seedling_spacing": (prepare, resolve_seedling_spacing),
}
