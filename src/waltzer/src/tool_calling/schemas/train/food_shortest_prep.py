from fractions import Fraction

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
    recipes = (
        "noodle bowl",
        "bean salad",
        "tomato soup",
        "egg wrap",
        "rice skillet",
        "lentil stew",
        "tofu stir-fry",
    )
    for _ in range(count):
        names = rng.sample(recipes, 3)
        times = rng.sample(range(5, 61), 3)
        yield {
            "options": "; ".join(
                f"{name}: {time} minutes" for name, time in zip(names, times)
            ),
            "choices": list(zip(names, times)),
        }


def prepare(*, task_id, case):
    recipe, _ = min(case["choices"], key=lambda choice: choice[1])
    return Decision(fields=case, arguments={"recipe": recipe})


def resolve(recipe):
    return f"Selected recipe: {recipe}."


def recipe_metric_cases(rng, count, field, maximum):
    for _ in range(count):
        recipes = rng.sample(
            (
                "noodle bowl",
                "bean salad",
                "tomato soup",
                "egg wrap",
                "rice skillet",
                "lentil stew",
            ),
            rng.randint(3, 5),
        )
        values = rng.sample(range(2, maximum + 1), len(recipes))
        yield {
            field: "; ".join(f"{name}={value}" for name, value in zip(recipes, values))
        }


def recipe_metrics(rows):
    return [
        (name, int(value))
        for name, value in (row.split("=") for row in rows.split("; "))
    ]


def cases_average_prep(rng, count):
    yield from recipe_metric_cases(rng, count, "prep_minutes", 60)


def resolve_average_prep(prep_minutes):
    values = recipe_metrics(prep_minutes)
    return f"{Fraction(sum(value for _, value in values), len(values))} minutes"


def cases_lowest_cook_time(rng, count):
    yield from recipe_metric_cases(rng, count, "cook_times", 90)


def resolve_lowest_cook_time(cook_times):
    return min(recipe_metrics(cook_times), key=lambda row: row[1])[0]


def cases_fewest_prep_steps(rng, count):
    yield from recipe_metric_cases(rng, count, "step_counts", 15)


def resolve_fewest_prep_steps(step_counts):
    return min(recipe_metrics(step_counts), key=lambda row: row[1])[0]


def cases_station_count(rng, count):
    for _ in range(count):
        methods = ("chop", "whisk", "blend", "knead", "grate")
        yield {"prep_methods": ", ".join(rng.choices(methods, k=rng.randint(3, 7)))}


def resolve_station_count(prep_methods):
    return str(len(set(prep_methods.split(", "))))


SCHEMA = Schema(
    id="food_select_shortest_prep",
    tools=(
        Tool(
            id="food_select_shortest_prep",
            names=(
                "report_selected_recipe",
                "acknowledge_chosen_recipe",
                "confirm_recipe_choice",
                "report_recipe_choice",
                "identify_selected_recipe",
                "acknowledge_selected_recipe",
                "return_chosen_recipe",
                "report_recipe_selection",
                "confirm_chosen_recipe",
                "acknowledge_recipe_choice",
            ),
            descriptions=(
                "Report the selected recipe identifier.",
                "Acknowledge the chosen preparation option.",
                "Return a confirmation naming the selected recipe.",
                "Report the recipe identifier supplied as the choice.",
                "Confirm the specified recipe selection.",
                "Acknowledge a previously chosen recipe by name.",
                "Return the provided recipe as the selection.",
                "Identify the recipe supplied as the selected option.",
                "Report the given recipe choice.",
                "Confirm the chosen recipe without comparing preparation times.",
            ),
            parameters=(Parameter(names=("recipe", "dish")),),
        ),
        Tool(
            id="choose_lowest_cook_time",
            names=("choose_lowest_cook_time",),
            descriptions=(
                "Select the dish requiring the least time on the heat, excluding preparation.",
            ),
            parameters=(Parameter(("cook_times",)),),
        ),
        Tool(
            id="report_average_prep_minutes",
            names=("report_average_prep_minutes",),
            descriptions=(
                "Calculate the mean preparation time for a group of recipes.",
            ),
            parameters=(Parameter(("prep_minutes",)),),
        ),
        Tool(
            id="choose_fewest_prep_steps",
            names=("choose_fewest_prep_steps",),
            descriptions=(
                "Select the recipe with the fewest listed preparation steps.",
            ),
            parameters=(Parameter(("step_counts",)),),
        ),
        Tool(
            id="estimate_menu_station_count",
            names=("estimate_menu_station_count",),
            descriptions=(
                "Estimate how many workstations a menu needs from its preparation methods.",
            ),
            parameters=(Parameter(("prep_methods",)),),
        ),
    ),
    tasks=(
        Task(
            id="shortest",
            traces=(
                (
                    User(
                        (
                            "Which recipe has the shortest prep time? {options}.",
                            "Choose the fastest to prepare from these options: {options}.",
                            "Select the recipe with the least preparation time: {options}.",
                            "From {options}, pick the quickest recipe to prepare.",
                            "Compare the preparation times and choose the shortest: {options}.",
                            "Which dish takes the fewest minutes to prepare? {options}.",
                            "Choose the minimum prep-time recipe among {options}.",
                            "Identify the fastest preparation option: {options}.",
                            "Pick the recipe that requires the least prep time from {options}.",
                            "Which of these recipes is quickest to prep: {options}?",
                            "Select the dish with the lowest listed preparation time: {options}.",
                            "Review {options} and choose the recipe with the shortest preparation time.",
                        )
                    ),
                    Call("food_select_shortest_prep"),
                    Assistant(("{result}", "The choice is confirmed. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="average_prep",
            traces=(
                (
                    User(
                        (
                            "What is the average prep time in minutes for these recipes? {prep_minutes} (recipe=minutes).",
                            "The prep schedule lists {prep_minutes} as recipe=minutes. Find the exact mean in minutes.",
                        )
                    ),
                    Call("report_average_prep_minutes"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_average_prep,
        ),
        Task(
            id="lowest_cook_time",
            traces=(
                (
                    User(
                        (
                            "Which dish spends the least time on the heat? {cook_times} (dish=minutes on heat).",
                            "Ignore chopping and other prep. Pick the dish with the smallest cooking time here: {cook_times} (dish=minutes).",
                        )
                    ),
                    Call("choose_lowest_cook_time"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_lowest_cook_time,
        ),
        Task(
            id="fewest_prep_steps",
            traces=(
                (
                    User(
                        (
                            "Which recipe has the fewest prep steps? {step_counts} (recipe=steps).",
                            "Pick the dish with the shortest preparation checklist by count: {step_counts} (recipe=steps).",
                        )
                    ),
                    Call("choose_fewest_prep_steps"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_fewest_prep_steps,
        ),
        Task(
            id="station_count",
            traces=(
                (
                    User(
                        (
                            "Assume one workstation per distinct preparation method. How many stations does this menu need? {prep_methods}.",
                            "For menu methods {prep_methods}, share a workstation whenever the methods match. How many are needed?",
                        )
                    ),
                    Call("estimate_menu_station_count"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_station_count,
        ),
    ),
)


SIMULATIONS = {
    "food_select_shortest_prep": (prepare, resolve),
    "report_average_prep_minutes": (direct_case, resolve_average_prep),
    "choose_lowest_cook_time": (direct_case, resolve_lowest_cook_time),
    "choose_fewest_prep_steps": (direct_case, resolve_fewest_prep_steps),
    "estimate_menu_station_count": (direct_case, resolve_station_count),
}
