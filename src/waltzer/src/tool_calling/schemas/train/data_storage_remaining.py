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
        capacity = rng.randint(100, 10000)
        yield {"capacity": str(capacity), "used": str(rng.randint(0, capacity))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(capacity, used):
    return f"{Decimal(capacity) - Decimal(used)} GB"


VOLUME_BLOCKS = {
    "VOL-archive": 4096,
    "VOL-cache": 8192,
    "VOL-warehouse": 65536,
    "VOL-media": 262144,
}


def fill_cases(rng, count):
    for case in cases(rng, count):
        yield {"capacity_gb": case["capacity"], "used_gb": case["used"]}


def resolve_fill(used_gb, capacity_gb):
    percent = Decimal(used_gb) * 100 / Decimal(capacity_gb)
    return f"{percent:.2f}%"


def growth_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "used_gb": case["used"],
            "daily_growth_gb": str(rng.randint(1, 150)),
            "days": str(rng.randint(1, 45)),
        }


def resolve_growth(used_gb, daily_growth_gb, days):
    return f"{Decimal(used_gb) + Decimal(daily_growth_gb) * int(days)} GB"


def block_cases(rng, count):
    for _ in range(count):
        yield {"volume_id": rng.choice(tuple(VOLUME_BLOCKS))}


def resolve_block(volume_id):
    return f"{VOLUME_BLOCKS[volume_id]:,} bytes"


def allocation_cases(rng, count):
    for _ in range(count):
        yield {"allocated_gb": str(rng.randint(10, 12000))}


def resolve_allocation(allocated_gb):
    gib = Decimal(allocated_gb) * 10**9 / 2**30
    return f"{gib:.2f} GiB"


SCHEMA = Schema(
    id="data_storage_capacity_remaining",
    tools=(
        Tool(
            id="data_storage_capacity_remaining",
            names=(
                "calculate_storage_remaining",
                "subtract_storage_used",
                "compute_storage_remaining",
                "calculate_free_storage",
                "find_unused_capacity",
                "subtract_used_capacity",
                "get_storage_headroom",
                "compute_available_gb",
                "remaining_storage_gb",
                "calculate_unused_storage",
            ),
            descriptions=(
                "Subtract used storage from capacity in GB.",
                "Calculate unused storage capacity.",
                "Compute capacity minus used storage in GB.",
                "Calculate free capacity by subtracting used GB.",
                "Find unused storage in GB from capacity and used amounts.",
                "Subtract used storage from total capacity in GB.",
                "Calculate storage headroom as capacity minus used, in GB.",
                "Compute available GB from capacity and usage.",
                "Return remaining storage in GB after subtracting usage.",
                "Calculate unused GB from the given capacity and used storage.",
            ),
            parameters=(
                Parameter(names=("capacity", "capacity_gb")),
                Parameter(names=("used", "used_gb")),
            ),
        ),
        Tool(
            id="calculate_storage_fill_percentage",
            names=("calculate_storage_fill_percentage",),
            descriptions=(
                "Report used capacity divided by total capacity as a percentage.",
            ),
            parameters=(
                Parameter(("used_gb",)),
                Parameter(("capacity_gb",)),
            ),
        ),
        Tool(
            id="estimate_storage_growth",
            names=("estimate_storage_growth",),
            descriptions=(
                "Project total used storage after a number of days at a given growth rate.",
            ),
            parameters=(
                Parameter(("used_gb",)),
                Parameter(("daily_growth_gb",)),
                Parameter(("days",)),
            ),
        ),
        Tool(
            id="lookup_volume_block_size",
            names=("lookup_volume_block_size",),
            descriptions=(
                "Return allocation block size in bytes for a sample storage volume.",
            ),
            parameters=(Parameter(("volume_id",)),),
        ),
        Tool(
            id="convert_allocated_storage_to_gib",
            names=("convert_allocated_storage_to_gib",),
            descriptions=(
                "Convert allocated storage from GB to GiB without computing free space.",
            ),
            parameters=(Parameter(("allocated_gb",)),),
        ),
    ),
    tasks=(
        Task(
            id="remaining",
            traces=(
                (
                    User(
                        (
                            "Storage capacity is {capacity} GB and {used} GB is used. Calculate remaining capacity as capacity minus used.",
                            "How much of {capacity} GB remains after {used} GB is used? Subtract used from capacity.",
                            "Find the free space in GB: capacity {capacity} GB, used {used} GB; subtract used from capacity.",
                            "With {capacity} GB total and {used} GB consumed, calculate capacity minus used in GB.",
                            "Compute the remaining GB by subtracting {used} GB used from {capacity} GB capacity.",
                            "How many GB are available if {used} GB of {capacity} GB is used? Use capacity minus used.",
                            "Subtract {used} GB of usage from the {capacity} GB capacity and report the remainder in GB.",
                            "A storage system has {capacity} GB capacity and {used} GB used. What is capacity minus used in GB?",
                            "Determine unused capacity in GB for {capacity} GB total and {used} GB used by subtraction.",
                            "Calculate free storage in GB as {capacity} GB minus {used} GB.",
                            "What is the remaining capacity in GB when {used} GB is subtracted from {capacity} GB?",
                            "Report storage headroom in GB: {capacity} GB capacity less {used} GB used.",
                        )
                    ),
                    Call("data_storage_capacity_remaining"),
                    Assistant(("Remaining: {result}.", "{result} remains.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="fill",
            traces=(
                (
                    User(
                        (
                            "The volume has {used_gb} GB used out of {capacity_gb} GB. How full is it as a percentage to two decimals?",
                            "Report utilization to two decimal places: {used_gb} GB consumed on a {capacity_gb} GB volume.",
                        )
                    ),
                    Call("calculate_storage_fill_percentage"),
                    Assistant(("Used capacity: {result}.",)),
                ),
            ),
            cases=fill_cases,
        ),
        Task(
            id="growth",
            traces=(
                (
                    User(
                        (
                            "Storage usage is {used_gb} GB and rises by {daily_growth_gb} GB per day. How much will be used in {days} days?",
                            "Project the occupied space after {days} days starting at {used_gb} GB and adding {daily_growth_gb} GB daily.",
                        )
                    ),
                    Call("estimate_storage_growth"),
                    Assistant(("Projected usage: {result}.",)),
                ),
            ),
            cases=growth_cases,
        ),
        Task(
            id="block_size",
            traces=(
                (
                    User(
                        (
                            "What is the sample volume {volume_id} configured to use as its allocation block size in bytes?",
                            "Look up the number of bytes per allocation block for {volume_id}.",
                        )
                    ),
                    Call("lookup_volume_block_size"),
                    Assistant(("Allocation block size: {result}.",)),
                ),
            ),
            cases=block_cases,
        ),
        Task(
            id="allocated_gib",
            traces=(
                (
                    User(
                        (
                            "Express the {allocated_gb} GB already allocated as GiB to two decimals. Do not calculate free space.",
                            "Convert an allocation of {allocated_gb} decimal GB into binary GiB, rounded to two places.",
                        )
                    ),
                    Call("convert_allocated_storage_to_gib"),
                    Assistant(("Allocated space: {result}.",)),
                ),
            ),
            cases=allocation_cases,
        ),
    ),
)


SIMULATIONS = {
    "data_storage_capacity_remaining": (prepare, resolve),
    "calculate_storage_fill_percentage": (direct_case, resolve_fill),
    "estimate_storage_growth": (direct_case, resolve_growth),
    "lookup_volume_block_size": (direct_case, resolve_block),
    "convert_allocated_storage_to_gib": (direct_case, resolve_allocation),
}
