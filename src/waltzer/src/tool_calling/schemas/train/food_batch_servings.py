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


def cases(rng, count):
    for _ in range(count):
        yield {
            "servings_per_batch": str(rng.randrange(2, 21)),
            "batches": str(rng.randrange(1, 16)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(servings_per_batch, batches):
    return str(int(servings_per_batch) * int(batches))


def cases_estimate_batches_for_guest_count(rng, count):
    for _ in range(count):
        yield {
            "guests": str(rng.randint(1, 120)),
            "servings_per_batch": str(rng.randint(2, 24)),
        }


def resolve_estimate_batches_for_guest_count(guests, servings_per_batch):
    size = int(servings_per_batch)
    return str((int(guests) + size - 1) // size)


def cases_scale_batch_ingredient_weight(rng, count):
    for case in cases(rng, count):
        yield {
            "weight_per_batch": str(rng.randrange(20, 601, 5)),
            "batches": case["batches"],
        }


def resolve_scale_batch_ingredient_weight(weight_per_batch, batches):
    return f"{Decimal(weight_per_batch) * int(batches)} g"


def cases_estimate_prep_shift_minutes(rng, count):
    for case in cases(rng, count):
        yield {
            "batches": case["batches"],
            "minutes_per_batch": str(rng.randrange(5, 61, 5)),
        }


def resolve_estimate_prep_shift_minutes(batches, minutes_per_batch):
    return f"{int(batches) * int(minutes_per_batch)} minutes"


def cases_report_serving_weight(rng, count):
    for case in cases(rng, count):
        yield {
            "batch_weight": str(rng.randrange(300, 3201, 5)),
            "servings_per_batch": case["servings_per_batch"],
        }


def resolve_report_serving_weight(batch_weight, servings_per_batch):
    return f"{Decimal(batch_weight) / int(servings_per_batch):.2f} g"


SCHEMA = Schema(
    id="food_servings_per_batch_and_batches",
    tools=(
        Tool(
            id="food_servings_per_batch_and_batches",
            names=(
                "calculate_batch_servings",
                "total_recipe_batch_servings",
                "multiply_batch_yield",
                "compute_serving_yield",
                "count_total_batch_servings",
                "derive_batch_portions",
                "calculate_complete_batch_yield",
                "get_batch_serving_total",
                "compute_recipe_portions",
                "sum_equal_batch_servings",
            ),
            descriptions=(
                "Multiply servings per batch by the number of complete batches.",
                "Calculate total portions from a batch yield and batch count.",
                "Compute the total servings produced by complete batches of equal yield.",
                "Find the combined serving yield using the servings per batch and number of batches.",
                "Determine how many portions all complete batches make.",
                "Multiply a recipe batch serving yield by the batch count.",
                "Calculate the serving count across identical complete batches.",
                "Work out the total portions from the number of batches and portions per batch.",
                "Compute the aggregate recipe yield in servings for the given batches.",
                "Return the product of the batch count and servings per batch.",
            ),
            parameters=(
                Parameter(names=("servings_per_batch", "batch_yield")),
                Parameter(names=("batches", "batch_count")),
            ),
        ),
        Tool(
            id="estimate_batches_for_guest_count",
            names=("estimate_batches_for_guest_count",),
            descriptions=("Round up the batches required for a fixed guest count.",),
            parameters=(
                Parameter(("guests",)),
                Parameter(("servings_per_batch",)),
            ),
        ),
        Tool(
            id="scale_batch_ingredient_weight",
            names=("scale_batch_ingredient_weight",),
            descriptions=("Scale one recipe ingredient by the number of batches.",),
            parameters=(
                Parameter(("weight_per_batch",)),
                Parameter(("batches",)),
            ),
        ),
        Tool(
            id="estimate_prep_shift_minutes",
            names=("estimate_prep_shift_minutes",),
            descriptions=("Estimate preparation minutes across several batches.",),
            parameters=(
                Parameter(("batches",)),
                Parameter(("minutes_per_batch",)),
            ),
        ),
        Tool(
            id="report_serving_weight",
            names=("report_serving_weight",),
            descriptions=(
                "Calculate the weight of one serving from one finished batch.",
            ),
            parameters=(
                Parameter(("batch_weight",)),
                Parameter(("servings_per_batch",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="total",
            traces=(
                (
                    User(
                        (
                            "A recipe makes {servings_per_batch} servings per batch. How many servings do {batches} complete batches make?",
                            "For {batches} batches at {servings_per_batch} servings each, what is the total serving count?",
                            "How many servings result from {batches} complete batches yielding {servings_per_batch} servings each?",
                            "Calculate the total yield of {batches} batches with {servings_per_batch} servings per batch.",
                            "Each complete batch makes {servings_per_batch} servings. What do {batches} batches make altogether?",
                            "Multiply {servings_per_batch} servings per batch by {batches} complete batches. What is the total?",
                            "What is the combined serving count for {batches} batches if each yields {servings_per_batch}?",
                            "With {servings_per_batch} servings in each batch, how many servings are in {batches} complete batches?",
                            "Find the total portions from {batches} complete batches of {servings_per_batch} servings apiece.",
                            "A batch yields {servings_per_batch} servings; determine the yield of {batches} full batches.",
                            "If I prepare {batches} complete batches at {servings_per_batch} servings each, how many servings will I have?",
                            "Compute the aggregate servings for {batches} batches producing {servings_per_batch} per batch.",
                        )
                    ),
                    Call("food_servings_per_batch_and_batches"),
                    Assistant(
                        (
                            "Together they make {result} servings.",
                            "The total is {result} servings.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="estimate_batches_for_guest_count",
            traces=(
                (
                    User(
                        (
                            "I’m serving {guests} guests, one portion each. A batch makes {servings_per_batch} portions. How many complete batches should I make?",
                            "What is the minimum number of full batches needed for {guests} people at one serving each if a batch yields {servings_per_batch} servings?",
                        )
                    ),
                    Call("estimate_batches_for_guest_count"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_estimate_batches_for_guest_count,
        ),
        Task(
            id="scale_batch_ingredient_weight",
            traces=(
                (
                    User(
                        (
                            "A batch uses {weight_per_batch} grams of flour. How many grams should I weigh out for {batches} batches?",
                            "Scale the ingredient from {weight_per_batch} g per batch to {batches} batches and give the total weight.",
                        )
                    ),
                    Call("scale_batch_ingredient_weight"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_scale_batch_ingredient_weight,
        ),
        Task(
            id="estimate_prep_shift_minutes",
            traces=(
                (
                    User(
                        (
                            "Each batch takes {minutes_per_batch} minutes to prepare. Working on {batches} batches sequentially, how many prep minutes should I allow?",
                            "Add up the prep time for {batches} batches at {minutes_per_batch} minutes each, with no overlap.",
                        )
                    ),
                    Call("estimate_prep_shift_minutes"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_estimate_prep_shift_minutes,
        ),
        Task(
            id="report_serving_weight",
            traces=(
                (
                    User(
                        (
                            "A finished batch weighs {batch_weight} g and makes {servings_per_batch} equal servings. How many grams per serving? Give two decimals.",
                            "Divide {batch_weight} g of finished food into {servings_per_batch} equal portions. What does each weigh to two decimal places?",
                        )
                    ),
                    Call("report_serving_weight"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_report_serving_weight,
        ),
    ),
)


SIMULATIONS = {
    "food_servings_per_batch_and_batches": (prepare, resolve),
    "estimate_batches_for_guest_count": (
        direct_case,
        resolve_estimate_batches_for_guest_count,
    ),
    "scale_batch_ingredient_weight": (
        direct_case,
        resolve_scale_batch_ingredient_weight,
    ),
    "estimate_prep_shift_minutes": (direct_case, resolve_estimate_prep_shift_minutes),
    "report_serving_weight": (direct_case, resolve_report_serving_weight),
}
