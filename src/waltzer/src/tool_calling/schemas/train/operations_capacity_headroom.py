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
        capacity = rng.randint(20, 1000)
        used = rng.randint(0, capacity)
        yield {"capacity": str(capacity), "used": str(used)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(capacity, used):
    return str(int(capacity) - int(used))


POOL_ALLOCATIONS = {
    "batch": "ingest: 80 units; transform: 120 units; export: 50 units",
    "interactive": "query: 140 units; preview: 60 units",
    "reports": "scheduled: 90 units; ad hoc: 40 units; archive: 30 units",
    "sandbox": "training: 45 units; demos: 80 units",
}


def usage_cases(rng, count):
    for case in cases(rng, count):
        yield {"used_units": case["used"], "total_units": case["capacity"]}


def resolve_usage(used_units, total_units):
    return f"{100 * int(used_units) / int(total_units):.1f}"


def forecast_cases(rng, count):
    for _ in range(count):
        yield {
            "free_units": str(rng.randint(0, 900)),
            "growth_per_day": str(rng.randint(2, 85)),
        }


def resolve_forecast(free_units, growth_per_day):
    free, growth = int(free_units), int(growth_per_day)
    return str((free + growth - 1) // growth)


def ratio_cases(rng, count):
    for case in cases(rng, count):
        yield {"reserved_units": case["used"], "provisioned_units": case["capacity"]}


def resolve_ratio(reserved_units, provisioned_units):
    from math import gcd

    reserved, provisioned = int(reserved_units), int(provisioned_units)
    factor = gcd(reserved, provisioned)
    return f"{reserved // factor}:{provisioned // factor}"


def allocation_cases(rng, count):
    for _ in range(count):
        yield {"pool_group": rng.choice(tuple(POOL_ALLOCATIONS))}


def resolve_allocation(pool_group):
    return POOL_ALLOCATIONS[pool_group]


SCHEMA = Schema(
    id="operations_capacity_headroom",
    tools=(
        Tool(
            id="operations_capacity_headroom",
            names=(
                "calculate_capacity_headroom",
                "compute_remaining_capacity",
                "subtract_used_capacity",
                "get_capacity_headroom",
                "calculate_unused_capacity",
                "compute_capacity_headroom",
                "find_remaining_capacity",
                "calculate_available_capacity",
                "compute_unused_capacity",
                "derive_remaining_capacity",
            ),
            descriptions=(
                "Subtract used capacity from total capacity.",
                "Calculate remaining capacity in units.",
                "Compute total capacity minus used capacity.",
                "Find the unused capacity from total and used units.",
                "Determine headroom by subtracting used units from total units.",
                "Calculate the number of capacity units remaining.",
                "Compute available capacity as total less used capacity.",
                "Return the difference between total and used capacity.",
                "Derive remaining units from capacity and usage.",
                "Find capacity headroom by subtracting usage from the total.",
            ),
            parameters=(
                Parameter(names=("capacity", "total_capacity")),
                Parameter(names=("used", "used_capacity")),
            ),
        ),
        Tool(
            id="calculate_capacity_usage_percent",
            names=("calculate_capacity_usage_percent",),
            descriptions=("Return used units as a percentage of total capacity.",),
            parameters=(Parameter(("used_units",)), Parameter(("total_units",))),
        ),
        Tool(
            id="forecast_capacity_exhaustion_days",
            names=("forecast_capacity_exhaustion_days",),
            descriptions=(
                "Estimate days until capacity runs out from free units and daily growth.",
            ),
            parameters=(Parameter(("free_units",)), Parameter(("growth_per_day",))),
        ),
        Tool(
            id="calculate_reserved_capacity_ratio",
            names=("calculate_reserved_capacity_ratio",),
            descriptions=(
                "Compare reserved units to provisioned capacity as a ratio.",
            ),
            parameters=(
                Parameter(("reserved_units",)),
                Parameter(("provisioned_units",)),
            ),
        ),
        Tool(
            id="list_capacity_unit_allocations",
            names=("list_capacity_unit_allocations",),
            descriptions=(
                "List capacity allocations by pool rather than totaling free units.",
            ),
            parameters=(Parameter(("pool_group",)),),
        ),
    ),
    tasks=(
        Task(
            id="headroom",
            traces=(
                (
                    User(
                        (
                            "Total capacity is {capacity} units and {used} are used. How many units of headroom remain?",
                            "Calculate remaining capacity as total minus used: total {capacity}, used {used} units.",
                            "How much capacity is left if {used} of {capacity} units are used?",
                            "Find the unused units given total capacity {capacity} and usage {used}.",
                            "Subtract {used} used units from the total capacity of {capacity}.",
                            "What is the headroom in units for capacity {capacity} with {used} used?",
                            "We have {capacity} units of capacity and use {used}; calculate the remainder.",
                            "Determine available capacity: {capacity} total units, {used} used units.",
                            "How many of the {capacity} capacity units remain after using {used}?",
                            "Compute total minus used for {capacity} capacity units and {used} used units.",
                            "Give me the remaining capacity when the total is {capacity} and usage is {used} units.",
                            "What's the unused capacity in units if the total is {capacity} and {used} are already used?",
                        )
                    ),
                    Call("operations_capacity_headroom"),
                    Assistant(
                        (
                            "Headroom: {result} units.",
                            "Remaining capacity: {result} units.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="usage",
            traces=(
                (
                    User(
                        (
                            "{used_units} of our {total_units} capacity units are in use. What percentage is occupied? Round to one decimal place.",
                            "Express {used_units} used units out of {total_units} total as a percentage to one decimal place.",
                        )
                    ),
                    Call("calculate_capacity_usage_percent"),
                    Assistant(
                        ("Usage is {result}%.", "{result}% of capacity is occupied.")
                    ),
                ),
            ),
            cases=usage_cases,
        ),
        Task(
            id="forecast",
            traces=(
                (
                    User(
                        (
                            "We have {free_units} free units and use {growth_per_day} more each day. After how many days will none remain? Round up to a whole day.",
                            "At {growth_per_day} new units per day, when will {free_units} units of headroom be exhausted? Give the first whole day when it runs out.",
                        )
                    ),
                    Call("forecast_capacity_exhaustion_days"),
                    Assistant(("Capacity runs out after {result} days.",)),
                ),
            ),
            cases=forecast_cases,
        ),
        Task(
            id="ratio",
            traces=(
                (
                    User(
                        (
                            "There are {reserved_units} reserved units out of {provisioned_units} provisioned. Give the simplified reserved-to-provisioned ratio.",
                            "Write {reserved_units} reserved against {provisioned_units} provisioned as a ratio in lowest terms, not as a percentage.",
                        )
                    ),
                    Call("calculate_reserved_capacity_ratio"),
                    Assistant(("The ratio is {result}.",)),
                ),
            ),
            cases=ratio_cases,
        ),
        Task(
            id="allocation",
            traces=(
                (
                    User(
                        (
                            "For the sample {pool_group} group, show the allocated units for each pool rather than giving a group total.",
                            "What capacity has been assigned to each individual pool in {pool_group}? Use the sample records.",
                        )
                    ),
                    Call("list_capacity_unit_allocations"),
                    Assistant(("Pool allocations: {result}.",)),
                ),
            ),
            cases=allocation_cases,
        ),
    ),
)


SIMULATIONS = {
    "operations_capacity_headroom": (prepare, resolve),
    "calculate_capacity_usage_percent": (prepare, resolve_usage),
    "forecast_capacity_exhaustion_days": (prepare, resolve_forecast),
    "calculate_reserved_capacity_ratio": (prepare, resolve_ratio),
    "list_capacity_unit_allocations": (prepare, resolve_allocation),
}
