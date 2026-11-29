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
            "green": str(rng.randint(1, 30)),
            "brown_parts": str(rng.randint(2, 5)),
            "green_parts": str(rng.choice((1, 2, 3))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(green, brown_parts, green_parts):
    from fractions import Fraction

    return str(Fraction(int(green) * int(brown_parts), int(green_parts)))


def pile_volume_cases(rng, count):
    for _ in range(count):
        yield {
            "brown_liters": str(rng.randint(8, 75)),
            "green_liters": str(rng.randint(3, 40)),
        }


def resolve_pile_volume(brown_liters, green_liters):
    return str(int(brown_liters) + int(green_liters))


def pile_moisture_cases(rng, count):
    for _ in range(count):
        low = rng.randint(38, 51)
        high = low + rng.randint(8, 18)
        reading = rng.choice(
            (
                low - rng.randint(1, 12),
                low,
                rng.randint(low, high),
                high,
                high + rng.randint(1, 12),
            )
        )
        yield {"moisture_percent": str(reading), "target_range": f"{low}-{high}"}


def resolve_pile_moisture(moisture_percent, target_range):
    low, high = map(int, target_range.split("-"))
    measured = int(moisture_percent)
    return "below" if measured < low else "above" if measured > high else "within"


BROWN_SOURCES = {
    ("Alder Ward", "autumn"): "fallen leaves and shredded cardboard",
    ("Alder Ward", "spring"): "untreated wood chips and straw",
    ("Birch Vale", "autumn"): "dry bracken and fallen leaves",
    ("Birch Vale", "spring"): "plain shredded paper and dry stalks",
}


def brown_sources_cases(rng, count):
    for _ in range(count):
        region, season = rng.choice(tuple(BROWN_SOURCES))
        yield {"region": region, "season": season}


def resolve_brown_sources(region, season):
    return BROWN_SOURCES[region, season]


# Sample dry-mass compositions: (percent carbon, percent nitrogen).
MATERIAL_COMPOSITION = {
    "straw": (42, 1),
    "dry leaves": (40, 2),
    "grass clippings": (34, 4),
    "coffee grounds": (48, 3),
}


def carbon_nitrogen_cases(rng, count):
    for _ in range(count):
        materials = rng.sample(tuple(MATERIAL_COMPOSITION), rng.choice((2, 3)))
        weights = [str(rng.randint(1, 30)) for _ in materials]
        yield {"materials": ", ".join(materials), "dry_weights": ", ".join(weights)}


def resolve_carbon_nitrogen(materials, dry_weights):
    from decimal import Decimal

    carbon = nitrogen = 0
    for material, weight in zip(
        materials.split(", "), map(int, dry_weights.split(", ")), strict=True
    ):
        carbon_pct, nitrogen_pct = MATERIAL_COMPOSITION[material]
        carbon += weight * carbon_pct
        nitrogen += weight * nitrogen_pct
    return f"{Decimal(carbon) / nitrogen:.1f}"


SCHEMA = Schema(
    id="agriculture_compost_ratio",
    tools=(
        Tool(
            id="agriculture_compost_ratio",
            names=(
                "calculate_compost_browns",
                "estimate_brown_material",
                "compute_compost_brown_volume",
                "find_browns_for_greens",
                "size_compost_brown_input",
                "determine_brown_volume",
                "calculate_brown_ratio_volume",
                "match_compost_materials",
                "derive_brown_material_amount",
                "compute_browns_from_ratio",
            ),
            descriptions=(
                "Calculate brown material volume from green volume and a brown-to-green volume ratio; return exact fractions if needed.",
                "Apply a brown:green volume ratio to a given green volume.",
                "Multiply green volume by brown parts over green parts, preserving exact fractions.",
                "Find liters of brown compost material matching the supplied greens and ratio.",
                "Determine brown volume from a green volume and the specified brown-to-green parts.",
                "Compute the exact brown material requirement for a compost mix.",
                "Apply the given brown-to-green proportions to the green volume.",
                "Calculate browns needed for greens using the stated volume ratio.",
                "Derive brown material volume, expressing nonintegers as exact fractions.",
                "Convert a green material volume into its corresponding brown volume using the ratio.",
            ),
            parameters=(
                Parameter(names=("green", "green_volume")),
                Parameter(names=("brown_parts",)),
                Parameter(names=("green_parts",)),
            ),
        ),
        Tool(
            id="estimate_compost_carbon_nitrogen",
            names=("estimate_compost_carbon_nitrogen",),
            descriptions=(
                "Estimate the carbon-to-nitrogen ratio from materials and dry weights.",
            ),
            parameters=(
                Parameter(("materials",)),
                Parameter(("dry_weights",)),
            ),
        ),
        Tool(
            id="calculate_compost_pile_volume",
            names=("calculate_compost_pile_volume",),
            descriptions=("Add the volumes of browns and greens already on hand.",),
            parameters=(
                Parameter(("brown_liters",)),
                Parameter(("green_liters",)),
            ),
        ),
        Tool(
            id="lookup_compost_brown_sources",
            names=("lookup_compost_brown_sources",),
            descriptions=("List locally available sources of dry compost material.",),
            parameters=(
                Parameter(("region",)),
                Parameter(("season",)),
            ),
        ),
        Tool(
            id="compare_compost_moisture",
            names=("compare_compost_moisture",),
            descriptions=("Compare measured pile moisture with its target range.",),
            parameters=(
                Parameter(("moisture_percent",)),
                Parameter(("target_range",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="ratio",
            traces=(
                (
                    User(
                        (
                            "For compost, use a brown:green volume ratio of {brown_parts}:{green_parts}. Given {green} liters of green material, how many liters of brown material are needed? Give an exact fraction if necessary.",
                            "At a {brown_parts}:{green_parts} brown-to-green volume ratio, how many liters of browns match {green} liters of greens? Use an exact fraction if needed.",
                            "You have {green} liters of greens. For a compost mix with {brown_parts} parts brown by volume to {green_parts} parts green, calculate the brown liters, using an exact fraction if needed.",
                            "How much brown material, in liters, accompanies {green} liters of green material at a brown:green volume ratio of {brown_parts}:{green_parts}? Keep any fractional result exact.",
                            "A compost recipe specifies {brown_parts}:{green_parts} brown to green by volume. The green supply is {green} liters; find the matching brown volume in liters as an exact fraction if necessary.",
                            "Scale {brown_parts} brown parts to {green_parts} green parts by volume for {green} liters of green compost material. Report brown liters, with an exact fraction where needed.",
                            "For {green} liters of greens, determine the liters of browns required by a {brown_parts}:{green_parts} brown-to-green volume mix; do not round fractional quantities.",
                            "What is the exact brown material volume in liters if {green} liters of green material must be mixed at {brown_parts} brown parts per {green_parts} green parts by volume? Give fractions when needed.",
                            "The green component measures {green} liters. Match it with brown material at a volume ratio of brown:green = {brown_parts}:{green_parts}, expressing the brown liters as an exact fraction if nonintegral.",
                            "Mix browns and greens in the volume proportions {brown_parts}:{green_parts}. Given {green} liters of the latter, calculate liters of the former and retain exact fractions.",
                            "Find the brown liters needed for {green} liters of green matter when the compost volume ratio is {brown_parts} brown to {green_parts} green. Use an exact fraction if the answer is not whole.",
                            "The recipe calls for {brown_parts} volumes of brown for every {green_parts} volumes of green. With {green} liters of green, report the required brown liters exactly, using a fraction if necessary.",
                        )
                    ),
                    Call("agriculture_compost_ratio"),
                    Assistant(
                        (
                            "Use {result} liters of brown material.",
                            "Brown material needed: {result} liters.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="pile_volume",
            traces=(
                (
                    User(
                        (
                            "I have {brown_liters} L of browns and {green_liters} L of greens on hand. How many liters are in the pile altogether?",
                            "If I combine {green_liters} liters of green material with {brown_liters} liters of brown material, what is the total starting volume?",
                        )
                    ),
                    Call("calculate_compost_pile_volume"),
                    Assistant(("{result} L of compost material.",)),
                ),
            ),
            cases=pile_volume_cases,
        ),
        Task(
            id="pile_moisture",
            traces=(
                (
                    User(
                        (
                            "The compost pile is at {moisture_percent}% moisture. Is that below, within, or above the inclusive {target_range}% target?",
                            "Compare this measured compost moisture of {moisture_percent}% to the preferred band of {target_range}%, including both endpoints.",
                        )
                    ),
                    Call("compare_compost_moisture"),
                    Assistant(("The moisture is {result} target.",)),
                ),
            ),
            cases=pile_moisture_cases,
        ),
        Task(
            id="brown_sources",
            traces=(
                (
                    User(
                        (
                            "In the sample compost directory, what dry brown materials can I get in {region} during {season}?",
                            "I need some browns for my pile this {season}. What does the fictional supplier guide list for {region}?",
                        )
                    ),
                    Call("lookup_compost_brown_sources"),
                    Assistant(("Listed brown materials: {result}.",)),
                ),
            ),
            cases=brown_sources_cases,
        ),
        Task(
            id="carbon_nitrogen",
            traces=(
                (
                    User(
                        (
                            "Estimate the carbon-to-nitrogen mass ratio for these sample compost materials: {materials}. Their dry weights in matching order are {dry_weights} kg. Round to one decimal place.",
                            "Using the sample material composition table, what C:N ratio results from mixing {materials} at respective dry masses of {dry_weights} kg?",
                        )
                    ),
                    Call("estimate_compost_carbon_nitrogen"),
                    Assistant(("Estimated C:N by mass: {result}:1.",)),
                ),
            ),
            cases=carbon_nitrogen_cases,
        ),
    ),
)


SIMULATIONS = {
    "agriculture_compost_ratio": (prepare, resolve),
    "calculate_compost_pile_volume": (prepare, resolve_pile_volume),
    "compare_compost_moisture": (prepare, resolve_pile_moisture),
    "lookup_compost_brown_sources": (prepare, resolve_brown_sources),
    "estimate_compost_carbon_nitrogen": (prepare, resolve_carbon_nitrogen),
}
