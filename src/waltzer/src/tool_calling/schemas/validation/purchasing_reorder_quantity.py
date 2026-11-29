from decimal import Decimal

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
        yield {
            "current": str(rng.randrange(0, 101)),
            "target": str(rng.randrange(0, 151)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(current, target):
    return str(max(0, int(target) - int(current)))


def surplus_cases(rng, count):
    for i in range(count):
        target = rng.randint(25, 150)
        offset = (-1, 0, 1)[i % 3] * rng.randint(1, 24)
        yield {"current": str(target + offset), "target": str(target)}


def above_stock_target(current, target):
    return str(max(0, int(current) - int(target)))


def fill_percent(current, target):
    return f"{Decimal(current) * 100 / Decimal(target):.2f}%"


def stockout_cases(rng, count):
    for i in range(count):
        usage = rng.randint(2, 30)
        full_days = rng.randint(0, 30)
        remainder = rng.randint(1, usage - 1) if i % 2 else 0
        yield {
            "current_stock": str(full_days * usage + remainder),
            "daily_usage": str(usage),
        }


def stockout_lead_time(current_stock, daily_usage):
    return f"{Decimal(current_stock) / Decimal(daily_usage):.2f}"


SCHEMA = Schema(
    id="purchasing_reorder_quantity",
    tools=(
        Tool(
            id="purchasing_reorder_quantity",
            names=(
                "calculate_reorder_quantity",
                "units_to_reorder",
                "compute_reorder_units",
                "find_reorder_quantity",
                "calculate_stock_shortfall",
                "reorder_quantity_for_target",
                "get_replenishment_quantity",
                "compute_stock_reorder",
                "determine_reorder_amount",
                "stock_units_to_target",
            ),
            descriptions=(
                "Calculate the nonnegative units needed to reach a stock target.",
                "Subtract current stock from target, using zero if stock already meets or exceeds the target.",
                "Compute target stock minus current stock, floored at zero.",
                "Find how many units are needed to reach the target, or zero when already met.",
                "Return the nonnegative difference between target and current stock.",
                "Determine the reorder quantity from current and target inventory, never below zero.",
                "Calculate the stock shortfall relative to target, with a minimum of zero.",
                "Get the units required to reach target stock without returning a negative quantity.",
                "Compute the replenishment quantity as the positive stock deficit or zero.",
                "Find the nonnegative stock quantity required to meet the target.",
            ),
            parameters=(
                Parameter(names=("current", "current_stock")),
                Parameter(names=("target", "target_stock")),
            ),
        ),
        Tool(
            id="inventory_target_fill_percent",
            names=("inventory_target_fill_percent",),
            descriptions=(
                "Express current stock as a percentage of the target stock.",
            ),
            parameters=(Parameter(("current",)), Parameter(("target",))),
        ),
        Tool(
            id="calculate_units_above_stock_target",
            names=("calculate_units_above_stock_target",),
            descriptions=("Report only excess units held above the target.",),
            parameters=(Parameter(("current",)), Parameter(("target",))),
        ),
        Tool(
            id="pallet_slots_for_inventory",
            names=("pallet_slots_for_inventory",),
            descriptions=(
                "Return the pallet slots needed to store the current units on hand.",
            ),
            parameters=(
                Parameter(("current_stock",)),
                Parameter(("units_per_pallet",)),
            ),
        ),
        Tool(
            id="estimate_stockout_lead_time",
            names=("estimate_stockout_lead_time",),
            descriptions=(
                "Estimate days until on-hand stock is exhausted at a constant usage rate.",
            ),
            parameters=(Parameter(("current_stock",)), Parameter(("daily_usage",))),
        ),
    ),
    tasks=(
        Task(
            id="reorder",
            traces=(
                (
                    User(
                        (
                            "Current stock is {current} units and the target is {target}. How many units should be reordered to reach the target? Use zero if already at or above target.",
                            "With {current} on hand and a target of {target}, calculate the nonnegative reorder quantity.",
                            "With {current} units in stock and a {target}-unit target, calculate the reorder amount, no less than zero.",
                            "How many units are needed to bring {current} on hand up to {target}? Reorder zero if already at or above target.",
                            "Find the nonnegative reorder quantity for current stock {current} and target {target}.",
                            "Target stock is {target}, current stock {current}; calculate units to reorder, using zero if the target is met or exceeded.",
                            "Replenish from {current} units to a target of {target}: how many units should be ordered, at minimum zero?",
                            "Calculate the stock shortfall from {current} to {target} units, flooring the reorder at zero.",
                            "Given {current} units on hand and target {target}, determine the reorder quantity; never use a negative amount.",
                            "How many units should be reordered for a {target} target and {current} current stock? Use zero at or above target.",
                            "Determine units needed to reach {target} from {current}, or zero if already there or higher.",
                            "Order enough to raise {current} units to {target}; give zero if stock already meets or exceeds the target.",
                        )
                    ),
                    Call("purchasing_reorder_quantity"),
                    Assistant(
                        (
                            "Reorder {result} units.",
                            "The reorder quantity is {result} units.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="stock_surplus",
            traces=(
                (
                    User(
                        (
                            "We have {current} units now against a target of {target}. What is the surplus? Report zero if stock is at or below target.",
                            "Only report units held in excess of the {target}-unit target. We have {current} on hand; do not give a deficit.",
                        )
                    ),
                    Call("calculate_units_above_stock_target"),
                    Assistant(
                        (
                            "Units above target: {result}.",
                            "There are {result} excess units.",
                        )
                    ),
                ),
            ),
            cases=surplus_cases,
        ),
        Task(
            id="target_fill",
            traces=(
                (
                    User(
                        (
                            "What percentage of the {target}-unit stock target does our current {current} units represent? Do not cap at 100%; report two decimal places.",
                            "Express {current} units on hand as a percentage of the {target}-unit target, rounding to two decimals without clipping overfill.",
                        )
                    ),
                    Call("inventory_target_fill_percent"),
                    Assistant(
                        ("Stock is at {result} of target.", "Target fill: {result}.")
                    ),
                ),
            ),
            cases=surplus_cases,
        ),
        Task(
            id="stockout_lead",
            traces=(
                (
                    User(
                        (
                            "If we have {current_stock} units and burn through {daily_usage} units a day at a constant rate with no replenishment, after how many days will stock run out? Include partial days to two decimals.",
                            "Estimate the days until stock reaches zero using {current_stock} on hand, no restocks, and continuous use at {daily_usage} units daily. Give two decimal places.",
                        )
                    ),
                    Call("estimate_stockout_lead_time"),
                    Assistant(
                        (
                            "Estimated time to stockout: {result} days.",
                            "Inventory will run out in about {result} days.",
                        )
                    ),
                ),
            ),
            cases=stockout_cases,
        ),
    ),
)


SIMULATIONS = {
    "purchasing_reorder_quantity": (prepare, resolve),
    "calculate_units_above_stock_target": (prepare, above_stock_target),
    "inventory_target_fill_percent": (prepare, fill_percent),
    "estimate_stockout_lead_time": (prepare, stockout_lead_time),
}
