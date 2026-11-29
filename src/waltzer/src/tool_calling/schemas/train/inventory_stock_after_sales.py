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
        stock = rng.randint(0, 1000)
        yield {"stock": str(stock), "sold": str(rng.randint(0, stock))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(stock, sold):
    return str(int(stock) - int(sold))


def cases_sell_through(rng, count):
    for _ in range(count):
        stock = rng.randint(1, 500)
        yield {"stock": str(stock), "sold": str(rng.randint(0, stock))}


def resolve_sell_through(stock, sold):
    percent = Decimal(sold) * 100 / Decimal(stock)
    return f"{percent:.2f}".rstrip("0").rstrip(".") + "%"


def cases_gross_revenue(rng, count):
    for _ in range(count):
        yield {
            "sold": str(rng.randint(0, 500)),
            "unit_price": f"{Decimal(rng.randint(100, 19999)) / 100:.2f}",
        }


def resolve_gross_revenue(sold, unit_price):
    return f"${int(sold) * Decimal(unit_price):.2f}"


def cases_stock_cover(rng, count):
    for _ in range(count):
        yield {
            "current_stock": str(rng.randint(0, 800)),
            "daily_sales": str(rng.randint(1, 50)),
        }


def resolve_stock_cover(current_stock, daily_sales):
    return f"{Decimal(current_stock) / Decimal(daily_sales):.2f} days"


def cases_full_cases(rng, count):
    for _ in range(count):
        yield {
            "sold": str(rng.randint(0, 600)),
            "case_size": str(rng.choice((6, 12, 16, 24, 48))),
        }


def resolve_full_cases(sold, case_size):
    return str(int(sold) // int(case_size))


SCHEMA = Schema(
    id="inventory_stock_after_sales",
    tools=(
        Tool(
            id="inventory_stock_after_sales",
            names=(
                "calculate_remaining_stock",
                "stock_after_sales",
                "subtract_sold_units",
                "compute_stock_remaining",
                "calculate_inventory_after_sales",
                "remaining_inventory",
                "compute_unsold_stock",
                "get_remaining_units",
                "subtract_sales_from_stock",
                "calculate_stock_balance",
            ),
            descriptions=(
                "Subtract units sold from starting stock.",
                "Calculate stock remaining after sales.",
                "Compute starting inventory minus units sold.",
                "Find the remaining units given starting stock and sales.",
                "Calculate the stock balance after subtracting sold units.",
                "Return the difference between initial stock and units sold.",
                "Work out unsold inventory from starting stock and sales.",
                "Determine remaining stock with no other inventory changes.",
                "Subtract the sales count from the initial inventory count.",
                "Compute units left after the specified sales.",
            ),
            parameters=(
                Parameter(names=("stock", "starting_stock")),
                Parameter(names=("sold", "units_sold")),
            ),
        ),
        Tool(
            id="compute_sell_through_percent",
            names=("compute_sell_through_percent",),
            descriptions=("Report sold units as a percentage of the opening stock.",),
            parameters=(
                Parameter(("stock",)),
                Parameter(("sold",)),
            ),
        ),
        Tool(
            id="calculate_unit_sales_revenue",
            names=("calculate_unit_sales_revenue",),
            descriptions=("Multiply units sold by their price to get gross revenue.",),
            parameters=(
                Parameter(("sold",)),
                Parameter(("unit_price",)),
            ),
        ),
        Tool(
            id="estimate_stock_days_cover",
            names=("estimate_stock_days_cover",),
            descriptions=(
                "Estimate how many days the current stock will last at an average daily sales rate.",
            ),
            parameters=(
                Parameter(("current_stock",)),
                Parameter(("daily_sales",)),
            ),
        ),
        Tool(
            id="split_sold_units_into_cases",
            names=("split_sold_units_into_cases",),
            descriptions=(
                "Report the number of full cases represented by units sold.",
            ),
            parameters=(
                Parameter(("sold",)),
                Parameter(("case_size",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="remaining",
            traces=(
                (
                    User(
                        (
                            "Starting with {stock} units, {sold} are sold. How many remain, assuming no other stock changes?",
                            "Calculate remaining stock after selling {sold} of {stock} units, with no other inventory changes.",
                            "Inventory begins at {stock} units and sales remove {sold}; there are no other changes. Find the units left.",
                            "With {stock} units initially and {sold} sold, what is the remaining stock if nothing else changes?",
                            "Subtract {sold} sold units from the starting inventory of {stock}; no other stock movements occur. Report the balance.",
                            "A stock of {stock} units has sales of {sold} units and no other changes. How many units are still on hand?",
                            "How much inventory remains when {sold} units are sold from {stock} units, assuming no other changes?",
                            "Given an initial stock of {stock} and sales of {sold}, determine the units left without any other inventory changes.",
                            "The only change to {stock} starting units is a sale of {sold}. Calculate the remaining units.",
                            "After selling {sold} units from a starting count of {stock}, find the inventory balance; nothing else changes.",
                            "From {stock} units in stock, remove {sold} sold units. Assuming no other changes, how many remain?",
                            "No stock changes occur apart from selling {sold} of the original {stock} units. Give the remaining quantity.",
                        )
                    ),
                    Call("inventory_stock_after_sales"),
                    Assistant(
                        ("{result} units remain.", "Remaining stock: {result} units.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sell_through",
            traces=(
                (
                    User(
                        (
                            "We opened with {stock} units and sold {sold}. What percentage of opening stock sold? Round to two decimal places if needed.",
                            "Express sales of {sold} out of {stock} opening units as a percentage, rounded to two decimal places if needed.",
                        )
                    ),
                    Call("compute_sell_through_percent"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_sell_through,
        ),
        Task(
            id="gross_revenue",
            traces=(
                (
                    User(
                        (
                            "Gross revenue before other adjustments: {sold} units sold at ${unit_price} each. How much is that?",
                            "What were gross sales in dollars for {sold} items priced at ${unit_price} per unit?",
                        )
                    ),
                    Call("calculate_unit_sales_revenue"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_gross_revenue,
        ),
        Task(
            id="stock_cover",
            traces=(
                (
                    User(
                        (
                            "At {daily_sales} units sold per day, how many days will {current_stock} units cover? Include fractional days to two decimal places.",
                            "With {current_stock} units on hand and average daily sales of {daily_sales}, estimate coverage in days to two decimals.",
                        )
                    ),
                    Call("estimate_stock_days_cover"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_stock_cover,
        ),
        Task(
            id="full_cases",
            traces=(
                (
                    User(
                        (
                            "How many full cases of {case_size} are represented by {sold} units sold? Ignore loose units.",
                            "Pack {sold} sold units into groups of {case_size} and report only how many complete cases that represents.",
                        )
                    ),
                    Call("split_sold_units_into_cases"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_full_cases,
        ),
    ),
)


SIMULATIONS = {
    "inventory_stock_after_sales": (prepare, resolve),
    "compute_sell_through_percent": (direct_case, resolve_sell_through),
    "calculate_unit_sales_revenue": (direct_case, resolve_gross_revenue),
    "estimate_stock_days_cover": (direct_case, resolve_stock_cover),
    "split_sold_units_into_cases": (direct_case, resolve_full_cases),
}
