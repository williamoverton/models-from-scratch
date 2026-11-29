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


RECIPES = {
    "R1": ("milk", "wheat", "eggs"),
    "R2": ("rice", "soy", "carrots"),
    "R3": ("peanuts", "tomatoes", "wheat"),
    "R4": ("eggs", "rice", "soy"),
}
ALLERGENS = ("milk", "eggs", "wheat", "peanuts", "soy")


def cases(rng, count):
    for _ in range(count):
        yield {
            "recipe_id": rng.choice(tuple(RECIPES)),
            "allergen": rng.choice(ALLERGENS),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(recipe_id, allergen):
    present = allergen in RECIPES[recipe_id]
    return (
        f"{allergen} is {'listed' if present else 'not listed'} in recipe {recipe_id}."
    )


EQUIPMENT_WARNINGS = {
    "R1": "Prepared on trays also used for soy.",
    "R2": "Prepared with utensils also used for peanuts.",
    "R3": "Prepared on surfaces also used for milk and eggs.",
    "R4": "No shared-equipment advisory is recorded; this is not an absence claim.",
}
OTHER_INGREDIENTS = {
    "R1": (),
    "R2": ("olive oil", "salt"),
    "R3": ("basil",),
    "R4": ("peas", "spring onions", "salt"),
}
LABEL_TERMS = {
    "milk": ("milk powder", "whey", "casein"),
    "eggs": ("egg white", "egg yolk", "ovalbumin"),
    "wheat": ("durum wheat", "wheat flour", "semolina (wheat)"),
    "peanuts": ("groundnuts", "peanut flour", "arachis nuts"),
    "soy": ("soya", "soybeans", "soy flour"),
}
PRINTED_ADVISORIES = (
    "May contain peanuts.",
    "Made on shared equipment with milk.",
    "Produced in a facility that handles wheat.",
    "May contain soy and egg.",
)


def cases_read_shared_equipment_warning(rng, count):
    for _ in range(count):
        yield {"recipe_id": rng.choice(tuple(EQUIPMENT_WARNINGS))}


def resolve_read_shared_equipment_warning(recipe_id):
    return EQUIPMENT_WARNINGS[recipe_id]


def cases_count_recipe_ingredients(rng, count):
    for _ in range(count):
        yield {"recipe_id": rng.choice(tuple(RECIPES))}


def resolve_count_recipe_ingredients(recipe_id):
    return str(len(RECIPES[recipe_id]) + len(OTHER_INGREDIENTS[recipe_id]))


def cases_lookup_allergen_label_synonyms(rng, count):
    for _ in range(count):
        yield {"allergen": rng.choice(tuple(LABEL_TERMS))}


def resolve_lookup_allergen_label_synonyms(allergen):
    return ", ".join(LABEL_TERMS[allergen])


def cases_compare_packaged_food_warnings(rng, count):
    for _ in range(count):
        first, other = rng.sample(PRINTED_ADVISORIES, 2)
        yield {"first_label": first, "second_label": rng.choice((first, other))}


def resolve_compare_packaged_food_warnings(first_label, second_label):
    return "Same wording" if first_label == second_label else "Different wording"


SCHEMA = Schema(
    id="food_check_recipe_allergen",
    tools=(
        Tool(
            id="food_check_recipe_allergen",
            names=(
                "check_recipe_allergen",
                "inspect_recipe_allergen",
                "lookup_recipe_allergen",
                "check_ingredient_allergen",
                "recipe_lists_allergen",
                "find_recipe_allergen",
                "verify_recipe_allergen_listing",
                "inspect_allergen_membership",
                "query_recipe_allergen_listing",
                "report_recipe_allergen_presence",
            ),
            descriptions=(
                "Check whether a named allergen is listed in a recipe; do not infer cross-contact.",
                "Look up exact allergen membership for a recipe.",
                "Report whether the specified recipe lists the named allergen as an ingredient.",
                "Inspect a recipe ingredient list for exact membership of the given allergen.",
                "Determine if the requested allergen appears in the selected recipe listing.",
                "Check the named allergen against the specified recipe ingredients, not cross-contact.",
                "Return whether the allergen is listed for the supplied recipe ID.",
                "Look for the exact allergen in a recipe’s listed ingredients.",
                "Report listed or not listed for a recipe and allergen pair.",
                "Check the recipe’s recorded ingredients for the specified allergen without inferring contamination.",
            ),
            parameters=(
                Parameter(names=("recipe_id", "recipe")),
                Parameter(names=("allergen", "substance")),
            ),
        ),
        Tool(
            id="read_shared_equipment_warning",
            names=("read_shared_equipment_warning",),
            descriptions=("Read the kitchen's shared-equipment warning for a recipe.",),
            parameters=(Parameter(("recipe_id",)),),
        ),
        Tool(
            id="lookup_allergen_label_synonyms",
            names=("lookup_allergen_label_synonyms",),
            descriptions=("List label terms associated with an allergen.",),
            parameters=(Parameter(("allergen",)),),
        ),
        Tool(
            id="count_recipe_ingredients",
            names=("count_recipe_ingredients",),
            descriptions=("Report the number of ingredients without naming them.",),
            parameters=(Parameter(("recipe_id",)),),
        ),
        Tool(
            id="compare_packaged_food_warnings",
            names=("compare_packaged_food_warnings",),
            descriptions=("Compare printed advisory warnings on two product labels.",),
            parameters=(
                Parameter(("first_label",)),
                Parameter(("second_label",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="check",
            traces=(
                (
                    User(
                        (
                            "Does recipe {recipe_id} list {allergen} as an ingredient?",
                            "Check recipe {recipe_id} for the allergen {allergen}.",
                            "Is {allergen} listed in recipe {recipe_id}?",
                            "Look up whether recipe {recipe_id} includes {allergen} in its ingredients.",
                            "Check the ingredient listing for {recipe_id}: is {allergen} present?",
                            "For recipe {recipe_id}, report whether {allergen} is listed.",
                            "Does the ingredient list of {recipe_id} contain {allergen}?",
                            "Inspect recipe {recipe_id} for the listed ingredient {allergen}.",
                            "Is {allergen} among the recorded ingredients for recipe {recipe_id}?",
                            "Find out if recipe {recipe_id} lists the allergen {allergen}.",
                            "Check exact ingredient membership of {allergen} in recipe {recipe_id}.",
                            "Does {recipe_id} have {allergen} on its ingredient list?",
                        )
                    ),
                    Call("food_check_recipe_allergen"),
                    Assistant(("{result}", "Ingredient check: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_shared_equipment_warning",
            traces=(
                (
                    User(
                        (
                            "What shared-equipment warning is recorded for recipe {recipe_id} in the sample kitchen? Quote it rather than inferring anything from ingredients.",
                            "Give me the recorded equipment-sharing advisory for {recipe_id}, not an allergen check or safety assessment.",
                        )
                    ),
                    Call("read_shared_equipment_warning"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_shared_equipment_warning,
        ),
        Task(
            id="count_recipe_ingredients",
            traces=(
                (
                    User(
                        (
                            "How many total ingredients are recorded for recipe {recipe_id} in the sample kitchen? Give only the count.",
                            "Count the entries on the entire ingredient list for {recipe_id}, not just the allergen entries.",
                        )
                    ),
                    Call("count_recipe_ingredients"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_recipe_ingredients,
        ),
        Task(
            id="lookup_allergen_label_synonyms",
            traces=(
                (
                    User(
                        (
                            "What example label terms does the sample glossary associate with {allergen}? This is a glossary lookup, not a safety check.",
                            "Give me the sample glossary entries listed under the allergen {allergen}, without evaluating a product.",
                        )
                    ),
                    Call("lookup_allergen_label_synonyms"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_lookup_allergen_label_synonyms,
        ),
        Task(
            id="compare_packaged_food_warnings",
            traces=(
                (
                    User(
                        (
                            "Compare these two printed warning texts for an exact match. Label A: `{first_label}` Label B: `{second_label}` Do not draw a safety conclusion.",
                            "Do these packages use identical advisory wording? First: `{first_label}` Second: `{second_label}` Compare text only.",
                        )
                    ),
                    Call("compare_packaged_food_warnings"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_compare_packaged_food_warnings,
        ),
    ),
)


SIMULATIONS = {
    "food_check_recipe_allergen": (prepare, resolve),
    "read_shared_equipment_warning": (
        direct_case,
        resolve_read_shared_equipment_warning,
    ),
    "count_recipe_ingredients": (direct_case, resolve_count_recipe_ingredients),
    "lookup_allergen_label_synonyms": (
        direct_case,
        resolve_lookup_allergen_label_synonyms,
    ),
    "compare_packaged_food_warnings": (
        direct_case,
        resolve_compare_packaged_food_warnings,
    ),
}
