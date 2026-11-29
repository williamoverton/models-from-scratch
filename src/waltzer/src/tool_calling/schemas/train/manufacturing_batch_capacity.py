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
        yield {"units": str(rng.randint(10, 250)), "capacity": str(rng.randint(5, 40))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(units, capacity):
    units, capacity = int(units), int(capacity)
    return str((units + capacity - 1) // capacity)


def overspill_cases(rng, count):
    for case in cases(rng, count):
        yield {"unit_count": case["units"], "units_per_batch": case["capacity"]}


def resolve_overspill(unit_count, units_per_batch):
    return str(int(unit_count) % int(units_per_batch))


def resolve_full_batches(unit_count, units_per_batch):
    return str(int(unit_count) // int(units_per_batch))


def changeover_cases(rng, count):
    for _ in range(count):
        yield {
            "batch_count": str(rng.randint(1, 40)),
            "minutes_per_changeover": str(rng.randint(4, 35)),
        }


def resolve_changeover(batch_count, minutes_per_changeover):
    return str(int(batch_count) * int(minutes_per_changeover))


def utilization_cases(rng, count):
    for _ in range(count):
        capacity = rng.randint(5, 80)
        yield {
            "loaded_units": str(rng.randint(0, capacity)),
            "batch_capacity": str(capacity),
        }


def resolve_utilization(loaded_units, batch_capacity):
    return f"{100 * int(loaded_units) / int(batch_capacity):.1f}%"


SCHEMA = Schema(
    id="manufacturing_batch_capacity",
    tools=(
        Tool(
            id="manufacturing_batch_capacity",
            names=(
                "calculate_batch_count",
                "plan_production_batches",
                "compute_required_batches",
                "determine_minimum_batches",
                "count_production_batches",
                "calculate_whole_batch_requirement",
                "estimate_batch_count",
                "find_batches_for_units",
                "compute_batch_capacity_requirement",
                "calculate_batches_needed",
            ),
            descriptions=(
                "Calculate the minimum whole batches needed at a fixed capacity.",
                "Divide units by batch capacity and round up.",
                "Find how many batches are required when each has a maximum unit capacity.",
                "Compute the whole batch count for a production quantity, counting a partial batch.",
                "Determine the minimum number of capacity-limited batches for the given units.",
                "Calculate production batch requirements by rounding the unit-to-capacity ratio up.",
                "Count the full and partial batches needed to produce the requested units.",
                "Return the smallest whole number of batches that can hold all units.",
                "Work out how many batches are needed at the specified units per batch.",
                "Compute the ceiling of units divided by batch capacity.",
            ),
            parameters=(
                Parameter(names=("units", "unit_count")),
                Parameter(names=("capacity", "units_per_batch")),
            ),
        ),
        Tool(
            id="count_full_production_batches",
            names=("count_full_production_batches",),
            descriptions=(
                "Count the completely filled batches, excluding any partial batch.",
            ),
            parameters=(Parameter(("unit_count",)), Parameter(("units_per_batch",))),
        ),
        Tool(
            id="calculate_batch_overspill",
            names=("calculate_batch_overspill",),
            descriptions=(
                "Return the units left after filling as many complete batches as possible.",
            ),
            parameters=(Parameter(("unit_count",)), Parameter(("units_per_batch",))),
        ),
        Tool(
            id="estimate_batch_changeover_time",
            names=("estimate_batch_changeover_time",),
            descriptions=(
                "Find total changeover time for a scheduled number of production batches.",
            ),
            parameters=(
                Parameter(("batch_count",)),
                Parameter(("minutes_per_changeover",)),
            ),
        ),
        Tool(
            id="calculate_batch_utilization",
            names=("calculate_batch_utilization",),
            descriptions=(
                "Return the percentage of a single batch's capacity that is occupied.",
            ),
            parameters=(Parameter(("loaded_units",)), Parameter(("batch_capacity",))),
        ),
    ),
    tasks=(
        Task(
            id="batches",
            traces=(
                (
                    User(
                        (
                            "Produce {units} units in batches of at most {capacity} units. How many whole batches are needed?",
                            "Each batch holds up to {capacity} units. Calculate the minimum batches for {units} units; a partial batch counts as one.",
                            "How many batches are required for {units} units if each batch can hold at most {capacity}?",
                            "Plan {units} units using a maximum of {capacity} per batch. Count any partial batch.",
                            "What's the minimum whole batch count for {units} units at a capacity of {capacity} units per batch?",
                            "A production run needs {units} units, with no more than {capacity} in a batch. How many batches will it take?",
                            "Divide {units} units into batches of up to {capacity}, rounding up to include any incomplete batch.",
                            "Find the number of batches needed to accommodate {units} units when capacity is {capacity} per batch.",
                            "With a {capacity}-unit batch limit, how many whole batches cover {units} units?",
                            "Schedule enough batches for {units} units, allowing at most {capacity} units per batch. How many are needed?",
                            "If each batch fits up to {capacity} units, determine the minimum batch count for {units} units.",
                            "Calculate the full and partial batches needed for {units} units at a maximum batch size of {capacity}.",
                        )
                    ),
                    Call("manufacturing_batch_capacity"),
                    Assistant(("{result} batches.", "Batches needed: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="overspill",
            traces=(
                (
                    User(
                        (
                            "Pack {unit_count} units into full batches of {units_per_batch}. How many units are left over for a partial batch?",
                            "Once all complete {units_per_batch}-unit batches have been taken from {unit_count} units, how many units remain loose?",
                        )
                    ),
                    Call("calculate_batch_overspill"),
                    Assistant(
                        (
                            "There are {result} units left over.",
                            "Partial-batch remainder: {result} units.",
                        )
                    ),
                ),
            ),
            cases=overspill_cases,
        ),
        Task(
            id="full_batches",
            traces=(
                (
                    User(
                        (
                            "Out of {unit_count} units, how many batches of exactly {units_per_batch} can I fill? Disregard any partial batch.",
                            "At {units_per_batch} units per batch and {unit_count} on hand, count only completely filled batches.",
                        )
                    ),
                    Call("count_full_production_batches"),
                    Assistant(
                        (
                            "Full batches: {result}.",
                            "You can fill {result} complete batches.",
                        )
                    ),
                ),
            ),
            cases=overspill_cases,
        ),
        Task(
            id="changeover",
            traces=(
                (
                    User(
                        (
                            "There are {batch_count} scheduled batches, each with a {minutes_per_changeover}-minute changeover before it. What total changeover time should I budget?",
                            "Allow {minutes_per_changeover} minutes of setup before each of {batch_count} runs, including the first. How many setup minutes is that overall?",
                        )
                    ),
                    Call("estimate_batch_changeover_time"),
                    Assistant(
                        (
                            "Budget {result} minutes for changeovers.",
                            "Total changeover time: {result} minutes.",
                        )
                    ),
                ),
            ),
            cases=changeover_cases,
        ),
        Task(
            id="utilization",
            traces=(
                (
                    User(
                        (
                            "This batch contains {loaded_units} units out of a capacity of {batch_capacity}. What percentage of capacity is occupied, to one decimal place?",
                            "How full is a {batch_capacity}-unit batch with {loaded_units} units loaded? Report the percentage to one decimal.",
                        )
                    ),
                    Call("calculate_batch_utilization"),
                    Assistant(
                        ("Batch utilization: {result}.", "The batch is {result} full.")
                    ),
                ),
            ),
            cases=utilization_cases,
        ),
    ),
)


SIMULATIONS = {
    "manufacturing_batch_capacity": (prepare, resolve),
    "calculate_batch_overspill": (direct_case, resolve_overspill),
    "count_full_production_batches": (direct_case, resolve_full_batches),
    "estimate_batch_changeover_time": (direct_case, resolve_changeover),
    "calculate_batch_utilization": (direct_case, resolve_utilization),
}
