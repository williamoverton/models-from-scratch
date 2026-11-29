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
        start = rng.randrange(0, 1440, 5)
        yield {
            "start": f"{start // 60:02d}:{start % 60:02d}",
            "minutes": str(rng.randrange(5, 361, 5)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(start, minutes):
    hour, minute = map(int, start.split(":"))
    total = hour * 60 + minute + int(minutes)
    day = "next day" if total >= 1440 else "same day"
    total %= 1440
    return f"{total // 60:02d}:{total % 60:02d} ({day})"


PREHEAT_MINUTES = {
    "convection": {"160": 7, "180": 9, "200": 12, "220": 15},
    "conventional": {"160": 9, "180": 12, "200": 15, "220": 19},
}


def cases_calculate_cook_start_window(rng, count):
    for case in cases(rng, count):
        serving = rng.choice((case["start"], f"00:{rng.randrange(60):02d}"))
        yield {"serving_time": serving, "cook_minutes": case["minutes"]}


def resolve_calculate_cook_start_window(serving_time, cook_minutes):
    hour, minute = map(int, serving_time.split(":"))
    day, start = divmod(hour * 60 + minute - int(cook_minutes), 1440)
    return f"{start // 60:02d}:{start % 60:02d} ({'previous day' if day < 0 else 'same day'})"


def cases_format_cook_timer_duration(rng, count):
    for _ in range(count):
        yield {"minutes": str(rng.randrange(0, 601))}


def resolve_format_cook_timer_duration(minutes):
    hours, remainder = divmod(int(minutes), 60)
    return f"{hours:02d}:{remainder:02d}:00"


def cases_estimate_oven_preheat_time(rng, count):
    for _ in range(count):
        mode = rng.choice(tuple(PREHEAT_MINUTES))
        yield {
            "oven_mode": mode,
            "target_temperature": rng.choice(tuple(PREHEAT_MINUTES[mode])),
        }


def resolve_estimate_oven_preheat_time(oven_mode, target_temperature):
    return f"{PREHEAT_MINUTES[oven_mode][target_temperature]} minutes"


COOKING_LOG_RECIPES = {
    "R-12": "tomato stew",
    "R-23": "baked squash",
    "R-41": "rice pilaf",
    "R-54": "roast carrots",
}


def cases_record_recipe_start_time(rng, count):
    for case in cases(rng, count):
        yield {
            "recipe_id": rng.choice(tuple(COOKING_LOG_RECIPES)),
            "start_time": case["start"],
        }


def resolve_record_recipe_start_time(recipe_id, start_time):
    return f"Recorded start for {COOKING_LOG_RECIPES[recipe_id]} ({recipe_id}): {start_time}."


SCHEMA = Schema(
    id="food_cooking_finish_time",
    tools=(
        Tool(
            id="food_cooking_finish_time",
            names=(
                "calculate_cooking_finish",
                "find_cooking_end_time",
                "compute_cooking_finish_time",
                "get_cooking_end_clock",
                "add_cooking_minutes",
                "determine_cooking_finish_time",
                "calculate_cooking_end_clock",
                "find_recipe_finish_time",
                "compute_cooking_end_time",
                "derive_cooking_finish_clock",
            ),
            descriptions=(
                "Add cooking minutes to a 24-hour start time and report the day.",
                "Calculate the finish clock time and whether it is on the same or next day.",
                "Add the cooking duration to the start and indicate same day or next day.",
                "Find the 24-hour finish time for a start time and duration in minutes, with the day rollover.",
                "Compute when cooking ends and report whether it finishes the same or next day.",
                "Determine the cooking end clock from a start and minutes, indicating the day.",
                "Return the finish time in 24-hour format with same-day or next-day status.",
                "Calculate the end time after the given cooking minutes, including day rollover.",
                "Find the clock time and day relation after adding a cooking duration.",
                "Add the duration to the cooking start and report the resulting clock and day.",
            ),
            parameters=(
                Parameter(names=("start", "start_time")),
                Parameter(names=("minutes", "duration_minutes")),
            ),
        ),
        Tool(
            id="estimate_oven_preheat_time",
            names=("estimate_oven_preheat_time",),
            descriptions=(
                "Estimate preheat minutes for a given oven and temperature.",
            ),
            parameters=(
                Parameter(("oven_mode",)),
                Parameter(("target_temperature",)),
            ),
        ),
        Tool(
            id="format_cook_timer_duration",
            names=("format_cook_timer_duration",),
            descriptions=("Format a duration in minutes as a timer display.",),
            parameters=(Parameter(("minutes",)),),
        ),
        Tool(
            id="record_recipe_start_time",
            names=("record_recipe_start_time",),
            descriptions=("Log when a recipe was started.",),
            parameters=(
                Parameter(("recipe_id",)),
                Parameter(("start_time",)),
            ),
        ),
        Tool(
            id="calculate_cook_start_window",
            names=("calculate_cook_start_window",),
            descriptions=(
                "Work backward from a serving time to estimate when cooking should start.",
            ),
            parameters=(
                Parameter(("serving_time",)),
                Parameter(("cook_minutes",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="finish",
            traces=(
                (
                    User(
                        (
                            "Cooking starts at {start} and takes {minutes} minutes. When does it finish? Specify same day or next day.",
                            "Find the finish time, including whether it is the same or next day, for {minutes} minutes of cooking beginning at {start}.",
                            "Starting at {start}, cook for {minutes} minutes. Give the finish time and whether it is the same or next day.",
                            "What time does cooking end if it starts at {start} and lasts {minutes} minutes? Include same-day or next-day status.",
                            "Add {minutes} cooking minutes to {start}; report the 24-hour finish time and day rollover.",
                            "Cooking begins at {start} for {minutes} minutes. When is it done, and is that the same day or next day?",
                            "Calculate the finish clock time for a {start} start and {minutes}-minute cooking duration, indicating same or next day.",
                            "If cooking runs {minutes} minutes from {start}, what is the end time and relative day?",
                            "At {start} I begin cooking for {minutes} minutes. State the finish time and whether it falls on the same or next day.",
                            "Work out the 24-hour end time after {minutes} minutes starting at {start}, noting same day or next day.",
                            "When will a {minutes}-minute cook begun at {start} finish? Include whether it rolls into the next day.",
                            "Give the finish time and same-day or next-day designation for cooking from {start} lasting {minutes} minutes.",
                        )
                    ),
                    Call("food_cooking_finish_time"),
                    Assistant(("Cooking finishes at {result}.", "Finish: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_cook_start_window",
            traces=(
                (
                    User(
                        (
                            "I want to serve at {serving_time}, and cooking takes {cook_minutes} minutes. When should I start to finish right at serving time? Include whether it’s the previous day.",
                            "Work back {cook_minutes} minutes from serving at {serving_time}. Give the 24-hour start time and specify same day or previous day.",
                        )
                    ),
                    Call("calculate_cook_start_window"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_calculate_cook_start_window,
        ),
        Task(
            id="format_cook_timer_duration",
            traces=(
                (
                    User(
                        (
                            "Show {minutes} minutes as an HH:MM:SS kitchen timer.",
                            "What should the timer display for a duration of {minutes} minutes? Use two digits each for hours, minutes and seconds.",
                        )
                    ),
                    Call("format_cook_timer_duration"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_format_cook_timer_duration,
        ),
        Task(
            id="estimate_oven_preheat_time",
            traces=(
                (
                    User(
                        (
                            "According to the demo oven’s timing chart, how long does it take to preheat from room temperature to {target_temperature} °C in {oven_mode} mode?",
                            "Give the sample oven’s recorded preheat estimate for {oven_mode} at {target_temperature} °C.",
                        )
                    ),
                    Call("estimate_oven_preheat_time"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_estimate_oven_preheat_time,
        ),
        Task(
            id="record_recipe_start_time",
            traces=(
                (
                    User(
                        (
                            "Log {start_time} as the actual start of recipe {recipe_id} in the sample cooking log.",
                            "Recipe {recipe_id} went on at {start_time}. Record that start time; don’t forecast a finish.",
                        )
                    ),
                    Call("record_recipe_start_time"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_record_recipe_start_time,
        ),
    ),
)


SIMULATIONS = {
    "food_cooking_finish_time": (prepare, resolve),
    "calculate_cook_start_window": (direct_case, resolve_calculate_cook_start_window),
    "format_cook_timer_duration": (direct_case, resolve_format_cook_timer_duration),
    "estimate_oven_preheat_time": (direct_case, resolve_estimate_oven_preheat_time),
    "record_recipe_start_time": (direct_case, resolve_record_recipe_start_time),
}
