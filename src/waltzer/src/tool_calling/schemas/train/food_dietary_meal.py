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
    meals = (
        "garden bowl",
        "lentil soup",
        "rice salad",
        "tofu plate",
        "bean stew",
        "vegetable wrap",
        "corn skillet",
    )
    allergens = ("dairy", "gluten", "nuts", "eggs")
    for _ in range(count):
        names = rng.sample(meals, 3)
        restrictions = rng.sample(allergens, 2)
        safe = rng.randrange(3)
        rows = []
        for i, name in enumerate(names):
            contents = (
                rng.sample(
                    [a for a in allergens if a not in restrictions], rng.randint(0, 2)
                )
                if i == safe
                else rng.sample(restrictions, rng.randint(1, 2))
            )
            rows.append((name, contents))
        options = "; ".join(
            f"{name}: contains {', '.join(contents) if contents else 'none of dairy, gluten, nuts, or eggs'}"
            for name, contents in rows
        )
        yield {
            "rows": rows,
            "restrictions": ", ".join(restrictions),
            "excluded": restrictions,
            "options": options,
        }


def prepare(*, task_id, case):
    meal = next(
        name
        for name, contents in case["rows"]
        if not set(contents).intersection(case["excluded"])
    )
    return Decision(fields=case, arguments={"meal": meal})


def resolve(meal):
    return f"Selected meal: {meal}."


MENU_TAGS = {
    "M-12": {
        "garden bowl": ("packed lunch", "cold plate"),
        "lentil soup": ("hot lunch",),
        "rice salad": ("packed lunch", "cold plate"),
        "tofu plate": ("hot lunch",),
    },
    "M-24": {
        "bean stew": ("hot lunch",),
        "vegetable wrap": ("packed lunch",),
        "corn skillet": ("side dish", "hot lunch"),
    },
}
DISH_NUTRITION = {
    "D-10": ("garden bowl", 320, 12, 50, 8),
    "D-21": ("lentil soup", 250, 14, 35, 6),
    "D-32": ("rice salad", 350, 9, 56, 10),
    "D-43": ("tofu plate", 410, 23, 39, 18),
}
INGREDIENT_SWAPS = {
    "lime juice": "lemon juice",
    "flat-leaf parsley": "curly parsley",
    "scallions": "chives",
    "fresh thyme": "fresh marjoram",
}


def cases_filter_menu_by_explicit_tag(rng, count):
    for _ in range(count):
        yield {
            "menu_id": rng.choice(tuple(MENU_TAGS)),
            "tag": rng.choice(("packed lunch", "cold plate", "hot lunch", "side dish")),
        }


def resolve_filter_menu_by_explicit_tag(menu_id, tag):
    return (
        ", ".join(dish for dish, tags in MENU_TAGS[menu_id].items() if tag in tags)
        or "No dishes have that tag"
    )


def cases_suggest_ingredient_replacement(rng, count):
    for _ in range(count):
        yield {"ingredient": rng.choice(tuple(INGREDIENT_SWAPS))}


def resolve_suggest_ingredient_replacement(ingredient):
    return INGREDIENT_SWAPS[ingredient]


def cases_read_dish_nutrition_panel(rng, count):
    for _ in range(count):
        yield {"dish_id": rng.choice(tuple(DISH_NUTRITION))}


def resolve_read_dish_nutrition_panel(dish_id):
    dish, calories, protein, carbs, fat = DISH_NUTRITION[dish_id]
    return f"{dish}: {calories} kcal; protein {protein} g; carbs {carbs} g; fat {fat} g"


ROSTER_PREFERENCES = {
    "G-108": "",
    "G-222": "prefers soup",
    "G-331": "",
    "G-443": "likes spicy sides",
}


def cases_save_guest_food_preferences(rng, count):
    options = (
        "prefers soup",
        "prefers cold lunches",
        "likes spicy sides",
        "prefers small portions",
    )
    for _ in range(count):
        yield {
            "guest_id": rng.choice(tuple(ROSTER_PREFERENCES)),
            "preferences": "; ".join(rng.sample(options, rng.randint(1, 2))),
        }


def resolve_save_guest_food_preferences(guest_id, preferences):
    previous = ROSTER_PREFERENCES[guest_id]
    if previous == preferences:
        return f"Preferences for {guest_id} are unchanged: {preferences}."
    action = "Updated" if previous else "Saved"
    return f"{action} preferences for {guest_id}: {preferences}."


SCHEMA = Schema(
    id="food_dietary_meal",
    tools=(
        Tool(
            id="food_dietary_meal",
            names=(
                "report_selected_meal",
                "acknowledge_chosen_meal",
                "confirm_meal_choice",
                "report_meal_choice",
                "identify_selected_dish",
                "acknowledge_selected_dish",
                "return_chosen_meal",
                "report_dish_selection",
                "confirm_chosen_dish",
                "record_meal_choice",
            ),
            descriptions=(
                "Report the selected meal by name.",
                "Acknowledge the supplied chosen meal.",
                "Return a confirmation naming the selected dish.",
                "Report the meal identifier supplied as the choice.",
                "Confirm the specified meal selection.",
                "Acknowledge a previously chosen meal by name.",
                "Return the provided dish as the selected meal.",
                "Identify the meal supplied as the selection.",
                "Report the given meal choice.",
                "Confirm the selected dish using its supplied name.",
            ),
            parameters=(Parameter(names=("meal", "dish")),),
        ),
        Tool(
            id="suggest_ingredient_replacement",
            names=("suggest_ingredient_replacement",),
            descriptions=(
                "Suggest a substitute for one ingredient without selecting a dish.",
            ),
            parameters=(Parameter(("ingredient",)),),
        ),
        Tool(
            id="filter_menu_by_explicit_tag",
            names=("filter_menu_by_explicit_tag",),
            descriptions=(
                "List menu entries bearing a requested label without examining ingredients.",
            ),
            parameters=(
                Parameter(("menu_id",)),
                Parameter(("tag",)),
            ),
        ),
        Tool(
            id="read_dish_nutrition_panel",
            names=("read_dish_nutrition_panel",),
            descriptions=("Retrieve a dish's calorie and macronutrient figures.",),
            parameters=(Parameter(("dish_id",)),),
        ),
        Tool(
            id="save_guest_food_preferences",
            names=("save_guest_food_preferences",),
            descriptions=("Store a guest's menu preferences for later use.",),
            parameters=(
                Parameter(("guest_id",)),
                Parameter(("preferences",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="diet",
            traces=(
                (
                    User(
                        (
                            "Select the meal containing none of these restricted ingredients: {restrictions}. Menu: {options}.",
                            "Choose the meal suitable for avoiding {restrictions}; listed contents are exhaustive for these restrictions. {options}.",
                            "Pick the meal that contains none of {restrictions} from this menu: {options}.",
                            "Using the listed contents, select the dish that avoids {restrictions}: {options}.",
                            "Which meal is free of the restricted ingredients {restrictions}? Menu: {options}.",
                            "Choose the option with no {restrictions} among these listed contents: {options}.",
                            "From {options}, select the meal whose contents exclude {restrictions}.",
                            "Find the meal suitable for someone avoiding {restrictions}; the menu lists its contents: {options}.",
                            "Compare the listed meal contents against {restrictions} and choose one containing neither restricted ingredient: {options}.",
                            "Select the dish without any of the restrictions {restrictions}, based on {options}.",
                            "Which option avoids all of {restrictions}? Choose from {options}.",
                            "Review {options} and select the meal with none of the restricted ingredients {restrictions}.",
                        )
                    ),
                    Call("food_dietary_meal"),
                    Assistant(("{result}", "Choice recorded. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="filter_menu_by_explicit_tag",
            traces=(
                (
                    User(
                        (
                            "For sample menu {menu_id}, list dishes explicitly tagged “{tag}”. Don’t infer tags from ingredients.",
                            "Which entries on menu {menu_id} carry the exact label “{tag}”? Only use tags on file.",
                        )
                    ),
                    Call("filter_menu_by_explicit_tag"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_filter_menu_by_explicit_tag,
        ),
        Task(
            id="suggest_ingredient_replacement",
            traces=(
                (
                    User(
                        (
                            "For flavor only, what is the sample substitution guide’s alternative to {ingredient}? This isn’t for an allergy.",
                            "I’m out of {ingredient}. Give the demo recipe guide’s suggested swap, without choosing a dish.",
                        )
                    ),
                    Call("suggest_ingredient_replacement"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_suggest_ingredient_replacement,
        ),
        Task(
            id="read_dish_nutrition_panel",
            traces=(
                (
                    User(
                        (
                            "What calories, protein, carbs and fat are on the sample nutrition panel for dish {dish_id}?",
                            "Read out the nutrition figures recorded for menu item {dish_id}: calories and grams of each macronutrient.",
                        )
                    ),
                    Call("read_dish_nutrition_panel"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_dish_nutrition_panel,
        ),
        Task(
            id="save_guest_food_preferences",
            traces=(
                (
                    User(
                        (
                            "Save these meal preferences for guest {guest_id} on the sample roster: {preferences}.",
                            "Put “{preferences}” on file for demo guest {guest_id}. Don’t select a meal yet.",
                        )
                    ),
                    Call("save_guest_food_preferences"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_save_guest_food_preferences,
        ),
    ),
)


SIMULATIONS = {
    "food_dietary_meal": (prepare, resolve),
    "filter_menu_by_explicit_tag": (direct_case, resolve_filter_menu_by_explicit_tag),
    "suggest_ingredient_replacement": (
        direct_case,
        resolve_suggest_ingredient_replacement,
    ),
    "read_dish_nutrition_panel": (direct_case, resolve_read_dish_nutrition_panel),
    "save_guest_food_preferences": (direct_case, resolve_save_guest_food_preferences),
}
