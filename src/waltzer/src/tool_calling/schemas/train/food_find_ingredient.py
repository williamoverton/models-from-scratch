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
    "chickpeas": "spiced stew",
    "spinach": "garden soup",
    "mushrooms": "herb skillet",
    "lentils": "country bake",
    "carrots": "market salad",
    "tofu": "rice bowl",
}


def cases(rng, count):
    for _ in range(count):
        yield {"ingredient": rng.choice(tuple(RECIPES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"ingredient": case["ingredient"]})


def resolve(ingredient):
    return f"{RECIPES[ingredient]} contains {ingredient}."


RECIPE_SECTIONS = {
    "soups and stews": ("spiced stew", "garden soup"),
    "oven and skillet": ("herb skillet", "country bake"),
    "bowls and salads": ("market salad", "rice bowl"),
}
INGREDIENT_CODES = {
    "chickpeas": "PAN-11",
    "spinach": "PAN-23",
    "mushrooms": "PAN-35",
    "lentils": "PAN-42",
    "carrots": "PAN-57",
    "tofu": "PAN-68",
}
INGREDIENT_UNITS = {
    "chickpeas": "cans",
    "spinach": "bunches",
    "mushrooms": "grams",
    "lentils": "cups",
    "carrots": "pieces",
    "tofu": "blocks",
}


def cases_search_recipe_title_prefix(rng, count):
    prefixes = [title.split()[0] for title in RECIPES.values()] + ["s", "r", "braised"]
    for _ in range(count):
        yield {"title_prefix": rng.choice(prefixes)}


def resolve_search_recipe_title_prefix(title_prefix):
    prefix = title_prefix.casefold()
    return (
        ", ".join(
            title for title in RECIPES.values() if title.casefold().startswith(prefix)
        )
        or "No matching recipe titles"
    )


def resolve_resolve_ingredient_catalog_code(ingredient):
    return INGREDIENT_CODES[ingredient]


def cases_read_recipe_collection_index(rng, count):
    for _ in range(count):
        yield {"section": rng.choice(tuple(RECIPE_SECTIONS))}


def resolve_read_recipe_collection_index(section):
    return ", ".join(RECIPE_SECTIONS[section])


def resolve_lookup_standard_ingredient_unit(ingredient):
    return INGREDIENT_UNITS[ingredient]


SCHEMA = Schema(
    id="food_find_recipe_ingredient",
    tools=(
        Tool(
            id="food_find_recipe_ingredient",
            names=(
                "find_sample_recipe",
                "lookup_recipe_by_ingredient",
                "find_sample_dish_by_ingredient",
                "query_sample_recipe_ingredient",
                "get_sample_recipe_for_ingredient",
                "lookup_sample_ingredient_recipe",
                "match_sample_recipe_ingredient",
                "find_sample_dish_with_ingredient",
                "retrieve_sample_recipe_match",
                "report_sample_ingredient_recipe",
            ),
            descriptions=(
                "Look up the recipe containing an ingredient in the fixed sample recipe collection.",
                "Find a matching dish in the sample recipe catalog by ingredient.",
                "Return the fixed sample recipe associated with the given ingredient.",
                "Look up which sample dish contains the specified ingredient.",
                "Find an ingredient’s associated dish in the fixed sample catalog.",
                "Report the sample recipe mapped to the given ingredient.",
                "Retrieve the matching recipe for an ingredient from the sample collection.",
                "Identify the sample dish associated with the supplied ingredient.",
                "Query the fixed sample ingredient-to-recipe mapping.",
                "Find the sample collection recipe that lists the given ingredient.",
            ),
            parameters=(Parameter(names=("ingredient", "component")),),
        ),
        Tool(
            id="search_recipe_title_prefix",
            names=("search_recipe_title_prefix",),
            descriptions=("Find recipe titles beginning with a given prefix.",),
            parameters=(Parameter(("title_prefix",)),),
        ),
        Tool(
            id="resolve_ingredient_catalog_code",
            names=("resolve_ingredient_catalog_code",),
            descriptions=("Look up a pantry catalog code for an ingredient name.",),
            parameters=(Parameter(("ingredient",)),),
        ),
        Tool(
            id="read_recipe_collection_index",
            names=("read_recipe_collection_index",),
            descriptions=("Read the titles filed under a recipe collection section.",),
            parameters=(Parameter(("section",)),),
        ),
        Tool(
            id="lookup_standard_ingredient_unit",
            names=("lookup_standard_ingredient_unit",),
            descriptions=("Return the catalog's usual measure for an ingredient.",),
            parameters=(Parameter(("ingredient",)),),
        ),
    ),
    tasks=(
        Task(
            id="find",
            traces=(
                (
                    User(
                        (
                            "Which recipe in the sample collection contains {ingredient}?",
                            "Find a sample recipe with {ingredient}.",
                            "Look up the sample dish containing {ingredient}.",
                            "In the sample recipe collection, which dish uses {ingredient}?",
                            "Identify the recipe associated with {ingredient} in the sample catalog.",
                            "Which sample recipe lists {ingredient} as an ingredient?",
                            "Find the dish with {ingredient} in the sample collection.",
                            "What is the sample recipe match for {ingredient}?",
                            "Search the sample recipes for one containing {ingredient}.",
                            "Name the sample dish that includes {ingredient}.",
                            "From the fixed sample collection, retrieve the recipe for {ingredient}.",
                            "Can you find which sample recipe contains {ingredient}?",
                        )
                    ),
                    Call("food_find_recipe_ingredient"),
                    Assistant(("{result}", "The match is: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="search_recipe_title_prefix",
            traces=(
                (
                    User(
                        (
                            "Which titles in the sample recipe collection start with “{title_prefix}”?",
                            "I only remember the opening text “{title_prefix}”. List sample recipe titles that begin with it.",
                        )
                    ),
                    Call("search_recipe_title_prefix"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_search_recipe_title_prefix,
        ),
        Task(
            id="resolve_ingredient_catalog_code",
            traces=(
                (
                    User(
                        (
                            "What is the sample pantry catalog code for {ingredient}?",
                            "Give me the inventory identifier for {ingredient}, not a recipe that uses it.",
                        )
                    ),
                    Call("resolve_ingredient_catalog_code"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_recipe_collection_index",
            traces=(
                (
                    User(
                        (
                            "Which recipe titles are filed under “{section}” in the sample collection index?",
                            "Open the sample index section “{section}” and list its recipe titles.",
                        )
                    ),
                    Call("read_recipe_collection_index"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_recipe_collection_index,
        ),
        Task(
            id="lookup_standard_ingredient_unit",
            traces=(
                (
                    User(
                        (
                            "What is the usual unit for {ingredient} in the sample ingredient catalog?",
                            "Read the sample pantry’s standard measure for {ingredient}, not an inventory count.",
                        )
                    ),
                    Call("lookup_standard_ingredient_unit"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
    ),
)


SIMULATIONS = {
    "food_find_recipe_ingredient": (prepare, resolve),
    "search_recipe_title_prefix": (direct_case, resolve_search_recipe_title_prefix),
    "resolve_ingredient_catalog_code": (
        direct_case,
        resolve_resolve_ingredient_catalog_code,
    ),
    "read_recipe_collection_index": (direct_case, resolve_read_recipe_collection_index),
    "lookup_standard_ingredient_unit": (
        direct_case,
        resolve_lookup_standard_ingredient_unit,
    ),
}
