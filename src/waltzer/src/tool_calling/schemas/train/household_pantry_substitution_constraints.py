"""Culinary preferences and measures in a fictional recipe notebook."""

from decimal import Decimal
from functools import partial
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


ML = {"cup": 250, "tbsp": 15, "tsp": 5}
# These notebook trials describe flavor and texture, not dietary safety.
RECIPE_BASES = {
    "berry oats": (
        "milk",
        "1",
        "cup",
        {
            "less creamy": (("water", "1"), ("oat drink", "1")),
            "nuttier flavor": (("almond drink", "1"), ("hazelnut drink", "1")),
        },
    ),
    "apple topping": (
        "maple syrup",
        "2",
        "tbsp",
        {
            "less sweet": (("apple juice", "1"), ("pear juice", "1")),
            "deeper flavor": (("date syrup", "0.5"), ("dark honey", "0.75")),
        },
    ),
    "carrot glaze": (
        "orange juice",
        "4",
        "tbsp",
        {
            "more tart": (("lemon juice", "0.5"), ("lime juice", "0.5")),
            "milder flavor": (("apple juice", "1"), ("pear juice", "1")),
        },
    ),
    "herb dressing": (
        "white vinegar",
        "3",
        "tsp",
        {
            "less sharp": (("rice vinegar", "1"), ("cider vinegar", "0.75")),
            "citrus flavor": (("lemon juice", "1"), ("lime juice", "0.75")),
        },
    ),
    "mushroom sauce": (
        "cream",
        "0.5",
        "cup",
        {
            "lighter texture": (("whole milk", "1"), ("oat drink", "1")),
            "more savory": (("mushroom broth", "1"), ("vegetable broth", "1")),
        },
    ),
    "sesame noodles": (
        "sesame oil",
        "2",
        "tbsp",
        {
            "milder flavor": (("grapeseed oil", "1"), ("canola oil", "1")),
            "nuttier flavor": (("walnut oil", "0.75"), ("peanut oil", "1")),
        },
    ),
    "tomato soup": (
        "chicken broth",
        "1.5",
        "cup",
        {
            "milder flavor": (("water", "1"), ("vegetable broth", "1")),
            "more savory": (("mushroom broth", "1"), ("beef broth", "0.75")),
        },
    ),
    "ginger spritz": (
        "ginger syrup",
        "2",
        "tbsp",
        {
            "less sweet": (("ginger tea", "1.5"), ("sparkling water", "1")),
            "fruitier flavor": (("pear juice", "1.5"), ("apple juice", "1.5")),
        },
    ),
}


def _recipe_trials():
    rng = Random("pantry notebook trials")
    for base, (original, amount, unit, preferences) in RECIPE_BASES.items():
        for prefix, scale in (("mini", "0.5"), ("standard", "1"), ("party", "2")):
            title = f"{prefix} {base}"
            portion = f"{(Decimal(amount) * Decimal(scale)).normalize():f}"
            trials = {
                taste: rng.choice(options) for taste, options in preferences.items()
            }
            yield title, (original, portion, unit, trials, preferences)


RECIPES = dict(_recipe_trials())
SHELVES = tuple(
    f"{level} {place} shelf"
    for place in ("pantry", "cupboard", "fridge")
    for level in ("top", "middle", "bottom")
)


def _shelf_inventory():
    rng = Random("pantry notebook inventory")
    items = sorted(
        {
            item
            for _, _, _, preferences in RECIPE_BASES.values()
            for options in preferences.values()
            for item, _ in options
        }
    )
    levels = (
        0,
        0,
        5,
        10,
        15,
        20,
        30,
        45,
        50,
        60,
        75,
        90,
        120,
        125,
        150,
        180,
        200,
        250,
        375,
        500,
        750,
    )
    return {shelf: {item: rng.choice(levels) for item in items} for shelf in SHELVES}


PANTRIES = _shelf_inventory()


def cases(rng, count, *, blocked=None):
    recipes = tuple(RECIPES)
    for _ in range(count):
        while True:
            recipe = rng.choice(recipes)
            _, _, _, trials, preferences = RECIPES[recipe]
            taste = rng.choice(tuple(preferences))
            excluded, _ = rng.choice(preferences[taste])
            if (
                blocked is None
                or ("item" not in find_swap(recipe, taste, excluded)) == blocked
            ):
                break
        item, _ = trials[taste]
        yield {
            "recipe": recipe,
            "taste": taste,
            "item": item,
            "excluded": excluded,
            "shelf": rng.choice(SHELVES),
            "amount": rng.choice(("0.5", "1", "1.5", "2", "3", "4")),
            "unit": rng.choice(("cup", "tbsp", "tsp")),
            "minimum": rng.choice(
                ("5", "10", "15", "25", "30", "45", "60", "90", "125", "250", "375")
            ),
        }


def recipe_amount(recipe):
    original, amount, unit, _, _ = RECIPES[recipe]
    return f"{amount} {unit} of {original}"


def find_swap(recipe, taste, exclude):
    _, amount, unit, trials, _ = RECIPES[recipe]
    item, ratio = trials[taste]
    if item == exclude:
        return {"summary": f"No tested swap meets that preference without {exclude}."}
    volume = f"{(Decimal(amount) * ML[unit] * Decimal(ratio)).normalize():f}"
    return {
        "item": item,
        "needed_ml": volume,
        "summary": f"The notebook calls for {volume} mL of {item}.",
    }


def stock_check(shelf, item, minimum_ml):
    on_hand = PANTRIES[shelf].get(item, 0)
    minimum = Decimal(minimum_ml)
    status = "enough" if on_hand >= minimum else "not enough"
    return f"{on_hand} mL of {item} on hand; {status} for {minimum_ml} mL."


def convert(amount, unit):
    volume = Decimal(amount) * ML[unit]
    return f"{volume.normalize():f} mL"


def replace(recipe, item, volume_ml):
    original, _, _, _, _ = RECIPES[recipe]
    return f"Replaced {original} with {volume_ml} mL of {item} in the sample {recipe} entry only."


STOCK_REQUEST = User(
    (
        "For {recipe}, I want ‘{taste}’ and dislike {excluded}. Find a tested swap, then check the {shelf} if there’s a match. Don’t edit.",
        "Can I make ‘{taste}’ {recipe} without {excluded} from the {shelf}? Use the sample trial’s ingredient and volume if one qualifies.",
        "I’d like {recipe}: {taste}, but no {excluded} by preference. Look up a tested swap and check the {shelf} only if it meets both preferences.",
    )
)
TRIAL = Call(
    "substitute",
    save_as="swap",
    recipe="{recipe}",
    taste="{taste}",
    exclude="{excluded}",
)


SCHEMA = Schema(
    id="household_pantry_substitution_constraints",
    offer_all_tools=True,
    tools=(
        Tool(
            "measure",
            ("read_recipe_measure", "get_notebook_base_amount"),
            (
                "Read the original ingredient and measure from a sample recipe.",
                "Look up the notebook’s unchanged ingredient quantity, not a substitute.",
            ),
            (Parameter(("recipe", "recipe_title")),),
        ),
        Tool(
            "substitute",
            ("find_recipe_swap", "read_culinary_trial"),
            (
                "Find a tested swap by culinary preference excluding the disliked ingredient; return required mL if found.",
                "Get the sample recipe’s flavor substitute and volume, or report a conflict with the excluded ingredient.",
            ),
            (
                Parameter(("recipe", "recipe_title")),
                Parameter(("taste", "culinary_preference")),
                Parameter(("exclude", "disliked_ingredient")),
            ),
        ),
        Tool(
            "stock",
            ("check_pantry_volume", "compare_shelf_supply"),
            (
                "Compare a sample shelf’s available ingredient volume with a minimum in mL.",
                "Read fictional stock and report whether an item meets the needed volume in mL.",
            ),
            (
                Parameter(("shelf", "shelf_label")),
                Parameter(("item", "ingredient")),
                Parameter(("minimum_ml", "needed_ml")),
            ),
        ),
        Tool(
            "convert",
            ("notebook_volume_to_ml", "convert_kitchen_measure"),
            (
                "Convert to mL using this notebook’s cup=250, tbsp=15, and tsp=5 convention.",
                "Convert a notebook amount from cup, tbsp or tsp to mL using its 250/15/5 factors.",
            ),
            (Parameter(("amount", "quantity")), Parameter(("unit", "source_unit"))),
        ),
        Tool(
            "replace",
            ("update_sample_recipe", "save_notebook_swap"),
            (
                "Replace the tracked ingredient in a sample recipe with the authorized item and volume in mL.",
                "Edit the fictional notebook’s ingredient entry using the given swap and mL amount.",
            ),
            (
                Parameter(("recipe", "recipe_title")),
                Parameter(("item", "replacement")),
                Parameter(("volume_ml", "replacement_ml")),
            ),
        ),
    ),
    tasks=(
        Task(
            "cook_from_stock",
            (
                (
                    STOCK_REQUEST,
                    TRIAL,
                    Call(
                        "stock",
                        shelf="{shelf}",
                        item="{swap.item}",
                        minimum_ml="{swap.needed_ml}",
                    ),
                    Assistant(("{swap.summary} On the {shelf}: {result}",)),
                ),
            ),
            partial(cases, blocked=False),
            case_count=88,
        ),
        Task(
            "cook_from_stock_blocked",
            (
                (
                    STOCK_REQUEST,
                    TRIAL,
                    Assistant(("{swap.summary} I didn’t check stock.",)),
                ),
            ),
            partial(cases, blocked=True),
            case_count=87,
        ),
        Task(
            "taste_with_exclusion",
            (
                (
                    User(
                        (
                            "What tested swap makes {recipe} ‘{taste}’ without {excluded}? I just dislike {excluded}; no stock check or edit.",
                            "Look for a notebook substitute for {recipe}: {taste}, but skip {excluded} for flavor reasons. Tell me the amount in mL if there’s a match.",
                            "I’m after ‘{taste}’ {recipe}, with no {excluded} by preference. Does the sample notebook have a swap that meets both constraints?",
                        )
                    ),
                    Call(
                        "substitute",
                        recipe="{recipe}",
                        taste="{taste}",
                        exclude="{excluded}",
                    ),
                    Assistant(("{result.summary}",)),
                ),
            ),
            cases,
        ),
        Task(
            "measure_before_deciding",
            (
                (
                    User(
                        (
                            "I might substitute something in {recipe}, but haven’t picked what. Read the original measure first and leave the sample entry alone.",
                            "Show me what the notebook currently calls for in {recipe}. I haven’t decided on a swap, so don’t update anything.",
                            "Before I decide whether to change the tracked ingredient in {recipe}, tell me its current name and amount from the notebook.",
                        )
                    ),
                    Call("measure", recipe="{recipe}"),
                    Assistant(
                        ("The notebook calls for {result}. I haven’t changed it.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "known_ingredient_stock",
            (
                (
                    User(
                        (
                            "Does the {shelf} have at least {minimum} mL of {item} for {recipe}? I’ve already chosen the ingredient.",
                            "I need {minimum} mL of {item}; check the sample pantry’s {shelf} rather than suggesting substitutions.",
                            "Compare the {item} on the {shelf} with my target of {minimum} mL. Just report whether there’s enough on hand.",
                        )
                    ),
                    Call(
                        "stock", shelf="{shelf}", item="{item}", minimum_ml="{minimum}"
                    ),
                    Assistant(("On the {shelf}: {result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "unit_equivalent",
            (
                (
                    User(
                        (
                            "How many mL is {amount} {unit} under the sample notebook’s volume convention?",
                            "My note for {recipe} says {amount} {unit}. Convert that to mL with the notebook’s own measures.",
                            "Express {amount} {unit} in milliliters using the fictional recipe notebook’s convention. No substitution needed.",
                        )
                    ),
                    Call("convert", amount="{amount}", unit="{unit}"),
                    Assistant(("That is {result} in this notebook’s convention.",)),
                ),
            ),
            cases,
        ),
        Task(
            "save_selected_swap",
            (
                (
                    User(
                        (
                            "I’ve decided on {minimum} mL of {item} for {recipe}. Replace the tracked ingredient with that in the sample notebook.",
                            "Make this edit to the fictional {recipe} entry: use {minimum} mL of {item} instead of its tracked ingredient.",
                            "Please save my chosen swap in {recipe}: change the tracked ingredient to {item}, {minimum} mL. No pantry check needed.",
                        )
                    ),
                    Call(
                        "replace",
                        recipe="{recipe}",
                        item="{item}",
                        volume_ml="{minimum}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
    ),
)


SIMULATIONS = {
    "measure": (direct_case, recipe_amount),
    "substitute": (direct_case, find_swap),
    "stock": (direct_case, stock_check),
    "convert": (direct_case, convert),
    "replace": (direct_case, replace),
}
