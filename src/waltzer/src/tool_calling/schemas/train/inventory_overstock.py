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
        products = rng.sample(
            (
                "mugs",
                "lamps",
                "bottles",
                "vases",
                "clocks",
                "notebooks",
                "pens",
                "rulers",
            ),
            3,
        )
        maximums = [rng.randint(10, 100) for _ in products]
        offsets = [rng.randint(1, 20), 0, -rng.randint(1, 9)]
        rng.shuffle(offsets)
        rows = [
            f"{product}|{maximum + offset}|{maximum}"
            for product, maximum, offset in zip(products, maximums, offsets)
        ]
        rng.shuffle(rows)
        yield {"inventory": "; ".join(rows)}


def prepare(*, task_id, case):
    rows = [row.strip().split("|") for row in case["inventory"].split(";")]
    product = next(
        product for product, stock, maximum in rows if int(stock) > int(maximum)
    )
    return Decision(fields=case, arguments={"product": product})


def resolve(product):
    return f"Flagged product {product}"


BIN_VOLUME_LITRES = {
    "compact tote": 12,
    "standard tote": 32,
    "deep crate": 55,
    "bulk bin": 110,
    "shallow tray": 8,
}


def cases_stock_ranking(rng, count):
    for _ in range(count):
        names = rng.sample(
            ("mugs", "lamps", "bottles", "vases", "pens", "rulers"), rng.randint(3, 5)
        )
        stocks = rng.sample(range(10, 111), len(names))
        yield {
            "stock_counts": "; ".join(
                f"{name}|{stock}|{rng.randint(20, 120)}"
                for name, stock in zip(names, stocks)
            )
        }


def resolve_stock_ranking(stock_counts):
    rows = [row.split("|") for row in stock_counts.split("; ")]
    return ", ".join(
        name for name, _, _ in sorted(rows, key=lambda row: int(row[1]), reverse=True)
    )


def cases_reorder_flag(rng, count):
    for _ in range(count):
        point = rng.randint(10, 50)
        yield {
            "product": rng.choice(("mugs", "lamps", "bottles", "pens")),
            "stock": str(point + rng.choice((-5, -1, 0, 1, 5))),
            "reorder_point": str(point),
        }


def resolve_reorder_flag(product, stock, reorder_point):
    if int(stock) <= int(reorder_point):
        return f"Flagged {product} for replenishment"
    return f"No replenishment flag for {product}"


def cases_bin_capacity(rng, count):
    for _ in range(count):
        yield {"bin_type": rng.choice(tuple(BIN_VOLUME_LITRES))}


def resolve_bin_capacity(bin_type):
    return f"{BIN_VOLUME_LITRES[bin_type]} L"


def cases_carrying_cost(rng, count):
    for _ in range(count):
        yield {
            "surplus_units": str(rng.randint(1, 150)),
            "monthly_cost_per_unit": f"{Decimal(rng.randint(5, 850)) / 100:.2f}",
        }


def resolve_carrying_cost(surplus_units, monthly_cost_per_unit):
    return f"${int(surplus_units) * Decimal(monthly_cost_per_unit):.2f} per month"


SCHEMA = Schema(
    id="inventory_overstock_maximum",
    tools=(
        Tool(
            id="inventory_overstock_maximum",
            names=(
                "flag_overstock",
                "flag_inventory_product",
                "mark_inventory_product",
                "flag_product_by_name",
                "mark_product",
                "tag_inventory_product",
                "flag_selected_product",
                "mark_selected_item",
                "record_product_flag",
                "set_product_flag",
            ),
            descriptions=(
                "Flag the supplied product.",
                "Flag a product identified by name.",
                "Mark the specified inventory product.",
                "Flag the selected product using its name.",
                "Apply a flag to the given product.",
                "Record a flag for the supplied inventory item.",
                "Mark a product identified by name.",
                "Set a flag on the selected item.",
                "Flag an inventory product specified by name.",
                "Mark the supplied product for attention.",
            ),
            parameters=(Parameter(names=("product", "item")),),
        ),
        Tool(
            id="rank_products_by_units",
            names=("rank_products_by_units",),
            descriptions=(
                "Rank products by stock count without considering individual limits.",
            ),
            parameters=(Parameter(("stock_counts",)),),
        ),
        Tool(
            id="flag_product_at_reorder_point",
            names=("flag_product_at_reorder_point",),
            descriptions=(
                "Flag a product when stock reaches its replenishment floor.",
            ),
            parameters=(
                Parameter(("product",)),
                Parameter(("stock",)),
                Parameter(("reorder_point",)),
            ),
        ),
        Tool(
            id="read_bin_volume_limit",
            names=("read_bin_volume_limit",),
            descriptions=("Find the volume one storage bin can hold.",),
            parameters=(Parameter(("bin_type",)),),
        ),
        Tool(
            id="calculate_overstock_carrying_cost",
            names=("calculate_overstock_carrying_cost",),
            descriptions=(
                "Price the holding cost of an already known surplus quantity.",
            ),
            parameters=(
                Parameter(("surplus_units",)),
                Parameter(("monthly_cost_per_unit",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="overstock",
            traces=(
                (
                    User(
                        (
                            "Flag the overstocked product in {inventory}. Entries are product|stock|maximum; overstock means stock strictly exceeds maximum.",
                            "Which product should be flagged for exceeding its maximum? {inventory}. Each entry is product|stock|maximum; stock equal to maximum is not overstocked.",
                            "Inventory entries are product|stock|maximum: {inventory}. Flag the product whose stock is strictly above its maximum; equality does not count.",
                            "Find and flag the overstocked product in {inventory}, formatted product|stock|maximum. Only stock greater than maximum qualifies.",
                            "For {inventory} (product|stock|maximum), flag the product exceeding its maximum; a stock equal to the maximum is not overstock.",
                            "Compare stock with maximum in {inventory}, where entries are product|stock|maximum. Flag the product strictly over its maximum.",
                            "Which item in {inventory} has stock greater than its maximum? Flag it. Entries are product|stock|maximum; equal values do not qualify.",
                            "Flag the product above its stock maximum from {inventory}. Each record is product|stock|maximum; being exactly at maximum is acceptable.",
                            "In these product|stock|maximum records, flag the only product whose stock exceeds its maximum, not one merely equal to it: {inventory}.",
                            "Use {inventory}, listed as product|stock|maximum, to flag the product with stock strictly greater than maximum.",
                            "The stock report {inventory} uses product|stock|maximum entries. Flag the product over its limit; equality with the limit is not overstock.",
                            "Identify and flag the product in {inventory} for which stock is higher than maximum. The entries are product|stock|maximum, and equality does not qualify.",
                        )
                    ),
                    Call("inventory_overstock_maximum"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="stock_ranking",
            traces=(
                (
                    User(
                        (
                            "Rank by stock on hand, largest first, ignoring limits. Entries are product|stock|maximum: {stock_counts}.",
                            "Put these products in descending order by units on hand, not by how close they are to maximum: {stock_counts} (product|stock|maximum).",
                        )
                    ),
                    Call("rank_products_by_units"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_stock_ranking,
        ),
        Task(
            id="reorder_flag",
            traces=(
                (
                    User(
                        (
                            "Flag {product} for replenishment if stock is at or below its reorder point. There are {stock} on hand; the point is {reorder_point}.",
                            "Check whether {product} needs a replenishment flag: on hand {stock}, reorder at {reorder_point} or fewer.",
                        )
                    ),
                    Call("flag_product_at_reorder_point"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_reorder_flag,
        ),
        Task(
            id="bin_capacity",
            traces=(
                (
                    User(
                        (
                            "What is the rated capacity in litres for a sample {bin_type}?",
                            "Look up how many litres one {bin_type} can hold in the storage catalog.",
                        )
                    ),
                    Call("read_bin_volume_limit"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_bin_capacity,
        ),
        Task(
            id="carrying_cost",
            traces=(
                (
                    User(
                        (
                            "What does it cost per month to hold {surplus_units} surplus units at ${monthly_cost_per_unit} per unit per month?",
                            "The surplus is already known: {surplus_units} units. Find the monthly holding cost at ${monthly_cost_per_unit} each.",
                        )
                    ),
                    Call("calculate_overstock_carrying_cost"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_carrying_cost,
        ),
    ),
)


SIMULATIONS = {
    "inventory_overstock_maximum": (prepare, resolve),
    "rank_products_by_units": (direct_case, resolve_stock_ranking),
    "flag_product_at_reorder_point": (direct_case, resolve_reorder_flag),
    "read_bin_volume_limit": (direct_case, resolve_bin_capacity),
    "calculate_overstock_carrying_cost": (direct_case, resolve_carrying_cost),
}
