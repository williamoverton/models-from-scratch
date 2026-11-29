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


FACTORS = {
    "milliliters": Decimal("1"),
    "liters": Decimal("1000"),
    "teaspoons": Decimal("5"),
    "tablespoons": Decimal("15"),
}


def cases(rng, count):
    for _ in range(count):
        source, target = rng.sample(tuple(FACTORS), 2)
        yield {
            "amount": str(rng.randrange(1, 101)),
            "source_unit": source,
            "target_unit": target,
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(amount, source_unit, target_unit):
    value = Decimal(amount) * FACTORS[source_unit] / FACTORS[target_unit]
    return f"{value.quantize(Decimal('0.01')):.2f} {target_unit}"


SPOON_CAPACITIES = {"UT-01": 2.5, "UT-02": 5, "UT-03": 10, "UT-04": 15}


def cases_parse_recipe_volume(rng, count):
    for _ in range(count):
        quantity = rng.choice((str(rng.randint(1, 20)), "0.5", "1/4", "1 1/2"))
        unit = rng.choice(tuple(FACTORS))
        ingredient = rng.choice(
            ("vanilla extract", "vegetable oil", "lemon juice", "water", "coconut milk")
        )
        yield {"ingredient_line": f"{quantity} {unit} {ingredient}"}


def resolve_parse_recipe_volume(ingredient_line):
    tokens = ingredient_line.split()
    unit_at = next(i for i, token in enumerate(tokens) if token in FACTORS)
    return " ".join(tokens[: unit_at + 1])


def cases_weigh_liquid_ingredient(rng, count):
    for _ in range(count):
        yield {
            "volume_ml": str(rng.randint(5, 600)),
            "density_g_per_ml": rng.choice(("0.79", "0.92", "1.00", "1.12", "1.42")),
        }


def resolve_weigh_liquid_ingredient(volume_ml, density_g_per_ml):
    return f"{Decimal(volume_ml) * Decimal(density_g_per_ml):.2f} g"


def cases_read_spoon_capacity(rng, count):
    for _ in range(count):
        yield {"utensil_id": rng.choice(tuple(SPOON_CAPACITIES))}


def resolve_read_spoon_capacity(utensil_id):
    return f"{SPOON_CAPACITIES[utensil_id]:g} mL"


def cases_estimate_pitcher_headroom(rng, count):
    for _ in range(count):
        capacity = rng.choice((500, 750, 1000, 1500, 2000))
        yield {
            "pitcher_ml": str(capacity),
            "filled_ml": str(rng.randrange(0, capacity + 1, 25)),
        }


def resolve_estimate_pitcher_headroom(pitcher_ml, filled_ml):
    return f"{int(pitcher_ml) - int(filled_ml)} mL"


SCHEMA = Schema(
    id="food_convert_volume_units",
    tools=(
        Tool(
            id="food_convert_volume_units",
            names=(
                "convert_recipe_volume",
                "translate_volume_units",
                "convert_cooking_volume",
                "calculate_recipe_volume_conversion",
                "change_recipe_volume_units",
                "translate_cooking_volume",
                "convert_metric_recipe_measurement",
                "compute_recipe_volume_equivalent",
                "express_recipe_volume_units",
                "convert_specified_volume",
            ),
            descriptions=(
                "Convert volume using 1 liter = 1000 mL, 1 teaspoon = 5 mL, and 1 tablespoon = 15 mL; round to two decimals.",
                "Convert recipe volume using the specified metric equivalents and two decimal places.",
                "Express a volume in the requested unit using 1000 mL per liter, 5 mL per teaspoon and 15 mL per tablespoon, rounded to two decimals.",
                "Convert between milliliters, liters, teaspoons and tablespoons using the given metric factors and two decimal places.",
                "Calculate a recipe volume in another supported unit with 1000 mL/L, 5 mL/tsp and 15 mL/tbsp, rounded to two decimals.",
                "Translate a volume between supported units using the specified milliliter equivalents, rounded to two decimals.",
                "Return a two-decimal conversion using 1000 mL per liter, 5 mL per teaspoon and 15 mL per tablespoon.",
                "Change recipe volume units using the fixed metric equivalents and round to two decimal places.",
                "Calculate the target volume from the source amount using the fixed liter, teaspoon and tablespoon factors, to two decimals.",
                "Convert the supplied recipe volume with 1000 mL per liter, 5 mL per teaspoon and 15 mL per tablespoon; round to hundredths.",
            ),
            parameters=(
                Parameter(names=("amount", "quantity")),
                Parameter(names=("source_unit", "from_unit")),
                Parameter(names=("target_unit", "to_unit")),
            ),
        ),
        Tool(
            id="weigh_liquid_ingredient",
            names=("weigh_liquid_ingredient",),
            descriptions=(
                "Estimate a liquid's mass in grams from its volume and density.",
            ),
            parameters=(
                Parameter(("volume_ml",)),
                Parameter(("density_g_per_ml",)),
            ),
        ),
        Tool(
            id="read_spoon_capacity",
            names=("read_spoon_capacity",),
            descriptions=(
                "Report the volume of a particular utensil from the kitchen inventory.",
            ),
            parameters=(Parameter(("utensil_id",)),),
        ),
        Tool(
            id="estimate_pitcher_headroom",
            names=("estimate_pitcher_headroom",),
            descriptions=(
                "Report how much capacity remains in a partially filled pitcher.",
            ),
            parameters=(
                Parameter(("pitcher_ml",)),
                Parameter(("filled_ml",)),
            ),
        ),
        Tool(
            id="parse_recipe_volume",
            names=("parse_recipe_volume",),
            descriptions=(
                "Extract the amount and unit from a recipe line without converting them.",
            ),
            parameters=(Parameter(("ingredient_line",)),),
        ),
    ),
    tasks=(
        Task(
            id="convert",
            traces=(
                (
                    User(
                        (
                            "Convert {amount} {source_unit} to {target_unit}. Use 1 liter = 1000 mL, 1 teaspoon = 5 mL and 1 tablespoon = 15 mL; round to two decimals.",
                            "How many {target_unit} are in {amount} {source_unit}? Use 1000 mL per liter, 5 mL per teaspoon and 15 mL per tablespoon, rounded to two decimals.",
                            "Express {amount} {source_unit} in {target_unit}, using 1000 mL per liter, 5 mL per teaspoon and 15 mL per tablespoon; round to two decimals.",
                            "Change {amount} {source_unit} into {target_unit}. Assume 1 liter = 1000 mL, 1 teaspoon = 5 mL, 1 tablespoon = 15 mL and give two decimal places.",
                            "What is {amount} {source_unit} in {target_unit}? Use 1 L = 1000 mL, 1 tsp = 5 mL, 1 tbsp = 15 mL; round to two decimals.",
                            "Calculate {target_unit} equivalent to {amount} {source_unit}, using 1000 mL/L, 5 mL/teaspoon and 15 mL/tablespoon, rounded to two decimals.",
                            "Convert the recipe volume {amount} {source_unit} to {target_unit}; use 1000 mL per liter, 5 mL per teaspoon, 15 mL per tablespoon and two decimal places.",
                            "Using 1 liter as 1000 mL, 1 teaspoon as 5 mL and 1 tablespoon as 15 mL, convert {amount} {source_unit} to {target_unit} and round to two decimals.",
                            "Please translate {amount} {source_unit} into {target_unit}. Use 1000 mL/L, 5 mL/tsp and 15 mL/tbsp; round to two decimals.",
                            "Find the volume in {target_unit} for {amount} {source_unit}, taking a liter as 1000 mL, teaspoon as 5 mL and tablespoon as 15 mL; round to two decimals.",
                            "Using 1000 mL per liter, 5 mL per teaspoon and 15 mL per tablespoon, how many {target_unit} equal {amount} {source_unit}? Round to two decimals.",
                            "Convert {amount} {source_unit} into {target_unit} with 1 L = 1000 mL, 1 tsp = 5 mL and 1 tbsp = 15 mL, reporting two decimal places.",
                        )
                    ),
                    Call("food_convert_volume_units"),
                    Assistant(
                        ("That is {result}.", "The converted volume is {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="parse_recipe_volume",
            traces=(
                (
                    User(
                        (
                            "Pull out the quantity and unit from “{ingredient_line}”. Keep the original unit.",
                            "Read this recipe line: “{ingredient_line}”. Give just the amount and unit as printed, without converting.",
                        )
                    ),
                    Call("parse_recipe_volume"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_parse_recipe_volume,
        ),
        Task(
            id="weigh_liquid_ingredient",
            traces=(
                (
                    User(
                        (
                            "How many grams should {volume_ml} mL of a liquid weigh at a density of {density_g_per_ml} g/mL? Give two decimals.",
                            "Estimate mass to two decimal places for {volume_ml} mL at {density_g_per_ml} grams per milliliter.",
                        )
                    ),
                    Call("weigh_liquid_ingredient"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_weigh_liquid_ingredient,
        ),
        Task(
            id="read_spoon_capacity",
            traces=(
                (
                    User(
                        (
                            "What capacity in mL is listed for spoon {utensil_id} in the sample kitchen inventory?",
                            "Read the recorded volume of utensil {utensil_id}. Give the inventory value, not a unit conversion.",
                        )
                    ),
                    Call("read_spoon_capacity"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_spoon_capacity,
        ),
        Task(
            id="estimate_pitcher_headroom",
            traces=(
                (
                    User(
                        (
                            "A {pitcher_ml} mL pitcher already contains {filled_ml} mL. How much more can it hold?",
                            "How many milliliters are still free in a pitcher rated for {pitcher_ml} mL with {filled_ml} mL inside?",
                        )
                    ),
                    Call("estimate_pitcher_headroom"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_estimate_pitcher_headroom,
        ),
    ),
)


SIMULATIONS = {
    "food_convert_volume_units": (prepare, resolve),
    "parse_recipe_volume": (direct_case, resolve_parse_recipe_volume),
    "weigh_liquid_ingredient": (direct_case, resolve_weigh_liquid_ingredient),
    "read_spoon_capacity": (direct_case, resolve_read_spoon_capacity),
    "estimate_pitcher_headroom": (direct_case, resolve_estimate_pitcher_headroom),
}
