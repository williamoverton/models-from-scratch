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
            "ingredient": rng.choice(("rice", "beans", "tomatoes")),
            "servings": str(rng.randrange(1, 101)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


RECIPE_METADATA = {
    "Market Bowl": (285, 12, 2),
    "Tomato Soup": (310, 9, 1),
    "Pantry Salad": (175, 10, 3),
}
VOLUME_PER_CUP = {"US": "236.59", "metric": "250", "imperial": "284.13"}


def cases_convert_ingredient_weight(rng, count):
    for _ in range(count):
        yield {"grams": str(rng.randint(10, 1800))}


def convert_ingredient_weight(grams):
    return f"{int(grams) / 28.349523125:.2f} oz"


def cases_get_recipe_total_yield_weight(rng, count):
    for _ in range(count):
        yield {
            "recipe_id": rng.choice(tuple(RECIPE_METADATA)),
            "servings": str(rng.randint(1, 24)),
        }


def get_recipe_total_yield_weight(recipe_id, servings):
    return str(RECIPE_METADATA[recipe_id][0] * int(servings))


def cases_get_ingredient_volume_per_cup(rng, count):
    for _ in range(count):
        yield {
            "ingredient": rng.choice(("milk", "water", "oil")),
            "cup_standard": rng.choice(tuple(VOLUME_PER_CUP)),
        }


def get_ingredient_volume_per_cup(ingredient, cup_standard):
    return VOLUME_PER_CUP[cup_standard]


def cases_estimate_recipe_prep_time(rng, count):
    for _ in range(count):
        yield {
            "recipe_id": rng.choice(tuple(RECIPE_METADATA)),
            "servings": str(rng.randint(1, 24)),
        }


def estimate_recipe_prep_time(recipe_id, servings):
    _, setup_minutes, minutes_per_serving = RECIPE_METADATA[recipe_id]
    return str(setup_minutes + minutes_per_serving * int(servings))


SCHEMA = Schema(
    id="recipe_scale",
    tools=(
        Tool(
            id="recipe_scale",
            names=(
                "scale_ingredient",
                "recipe_amount",
                "calculate_ingredient_grams",
                "scale_recipe_component",
                "get_scaled_ingredient_amount",
                "calculate_recipe_ingredient",
                "find_ingredient_amount",
                "get_recipe_grams",
                "compute_ingredient_quantity",
                "scale_sample_recipe_ingredient",
            ),
            descriptions=(
                "Calculate grams of an ingredient in a sample recipe scaled from two servings.",
                "Look up and scale an ingredient amount for a sample recipe.",
                "Compute the sample recipe ingredient's grams for the requested servings.",
                "Scale a sample recipe component from its two-serving amount.",
                "Get the amount of a sample recipe ingredient in grams for a serving count.",
                "Calculate the grams of a named ingredient for the specified portions.",
                "Find the scaled ingredient quantity in the sample recipe.",
                "Determine the sample recipe's ingredient weight for the requested servings.",
                "Return the ingredient grams after scaling the two-serving recipe.",
                "Calculate a sample recipe component's weight for the given number of servings.",
            ),
            parameters=(
                Parameter(names=("ingredient", "component")),
                Parameter(names=("servings", "portions")),
            ),
        ),
        Tool(
            id="convert_ingredient_weight",
            names=("convert_ingredient_weight",),
            descriptions=(
                "Convert a supplied ingredient weight from grams to ounces.",
            ),
            parameters=(Parameter(("grams",)),),
        ),
        Tool(
            id="get_recipe_total_yield_weight",
            names=("get_recipe_total_yield_weight",),
            descriptions=("Return the total finished weight for a batch size.",),
            parameters=(Parameter(("recipe_id",)), Parameter(("servings",))),
        ),
        Tool(
            id="get_ingredient_volume_per_cup",
            names=("get_ingredient_volume_per_cup",),
            descriptions=(
                "Return the volume of a cup of an ingredient in milliliters.",
            ),
            parameters=(Parameter(("ingredient",)), Parameter(("cup_standard",))),
        ),
        Tool(
            id="estimate_recipe_prep_time",
            names=("estimate_recipe_prep_time",),
            descriptions=("Estimate preparation time for a given batch size.",),
            parameters=(Parameter(("recipe_id",)), Parameter(("servings",))),
        ),
    ),
    tasks=(
        Task(
            id="scale",
            traces=(
                (
                    User(
                        (
                            "How many grams of {ingredient} are needed for {servings} servings of the sample recipe?",
                            "Scale the sample recipe's {ingredient} to {servings} servings.",
                            "Calculate {ingredient} grams for {servings} servings of the sample recipe.",
                            "For {servings} portions of the sample recipe, how much {ingredient} in grams?",
                            "Find the sample recipe’s {ingredient} weight for {servings} servings.",
                            "What is the scaled amount of {ingredient} in grams for {servings} sample recipe servings?",
                            "Determine grams of {ingredient} for a {servings}-serving sample recipe.",
                            "I need {servings} servings of the sample recipe; calculate the {ingredient} in grams.",
                            "How much {ingredient}, by weight, goes into {servings} servings of the sample recipe?",
                            "Give the grams of {ingredient} required to make the sample recipe for {servings}.",
                            "Work out the sample recipe quantity of {ingredient} in grams for {servings} portions.",
                            "For a sample recipe scaled to {servings} servings, report the {ingredient} grams.",
                        )
                    ),
                    Call("recipe_scale"),
                    Assistant(
                        (
                            "Use {result} grams of {ingredient}.",
                            "For {servings} servings, use {result} grams.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="convert_ingredient_weight",
            traces=(
                (
                    User(
                        (
                            "I weighed out {grams} g of an ingredient. What is that in ounces to two decimal places?",
                            "Convert {grams} grams on my kitchen scale to ounces and round to the nearest hundredth.",
                        )
                    ),
                    Call("convert_ingredient_weight"),
                    Assistant(("That is {result}.", "{result}")),
                ),
            ),
            cases=cases_convert_ingredient_weight,
        ),
        Task(
            id="get_recipe_total_yield_weight",
            traces=(
                (
                    User(
                        (
                            "How much does the finished {recipe_id} yield in grams if I make {servings} servings?",
                            "What is the estimated total prepared weight of {servings} portions of {recipe_id}?",
                        )
                    ),
                    Call("get_recipe_total_yield_weight"),
                    Assistant(("The finished batch weighs {result} g.", "{result}")),
                ),
            ),
            cases=cases_get_recipe_total_yield_weight,
        ),
        Task(
            id="get_ingredient_volume_per_cup",
            traces=(
                (
                    User(
                        (
                            "How many millilitres is one {cup_standard} cup of {ingredient}?",
                            "My recipe calls for one {cup_standard} measuring cup of {ingredient}. Convert that volume to millilitres.",
                        )
                    ),
                    Call("get_ingredient_volume_per_cup"),
                    Assistant(("One cup is {result} mL.", "{result}")),
                ),
            ),
            cases=cases_get_ingredient_volume_per_cup,
        ),
        Task(
            id="estimate_recipe_prep_time",
            traces=(
                (
                    User(
                        (
                            "What is the prep-only time estimate for {servings} servings of {recipe_id}?",
                            "How many prep minutes should I set aside for {recipe_id} when making {servings} portions, excluding cooking time?",
                        )
                    ),
                    Call("estimate_recipe_prep_time"),
                    Assistant(("Allow {result} minutes to prep.", "{result}")),
                ),
            ),
            cases=cases_estimate_recipe_prep_time,
        ),
    ),
)


def resolve(ingredient, servings):
    grams_for_two = {"rice": 100, "beans": 150, "tomatoes": 200}
    return str(grams_for_two[ingredient] * int(servings) // 2)


SIMULATIONS = {
    "recipe_scale": (prepare, resolve),
    "convert_ingredient_weight": (prepare, convert_ingredient_weight),
    "get_recipe_total_yield_weight": (prepare, get_recipe_total_yield_weight),
    "get_ingredient_volume_per_cup": (prepare, get_ingredient_volume_per_cup),
    "estimate_recipe_prep_time": (prepare, estimate_recipe_prep_time),
}
