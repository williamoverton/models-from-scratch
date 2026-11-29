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
    ingredients = ("rice", "beans", "flour", "tomatoes", "onions", "lentils", "carrots")
    for _ in range(count):
        names = rng.sample(ingredients, 3)
        shortage = rng.randrange(3)
        rows = []
        for i, name in enumerate(names):
            required = rng.randint(3, 20)
            available = (
                rng.randrange(required)
                if i == shortage
                else rng.randint(required, required + 10)
            )
            rows.append((name, required, available))
        yield {
            "rows": rows,
            "options": "; ".join(
                f"{name}: need {need} units, have {have} units"
                for name, need, have in rows
            ),
        }


def prepare(*, task_id, case):
    name = next(name for name, need, have in case["rows"] if have < need)
    return Decision(fields=case, arguments={"ingredient": name})


def resolve(ingredient):
    return f"Flagged ingredient: {ingredient}."


CASE_QUANTITIES = {
    ("RICE", "SUP-01"): 12,
    ("RICE", "SUP-02"): 20,
    ("FLOUR", "SUP-01"): 8,
    ("FLOUR", "SUP-02"): 16,
}


def stock_cases(rng, count):
    names = ("rice", "beans", "flour", "tomatoes", "onions", "lentils", "carrots")
    for _ in range(count):
        entries = []
        for name in rng.sample(names, 3):
            on_hand = rng.choice((0, rng.randint(1, 20)))
            needed = rng.choice((0, rng.randint(1, 20)))
            entries.append(f"{name}: {on_hand} on hand, {needed} needed")
        yield {"stock_levels": "; ".join(entries)}


def _on_hand(stock_levels):
    for entry in stock_levels.split("; "):
        name, levels = entry.split(": ", 1)
        yield name, int(levels.split()[0])


def resolve_list_pantry_items_at_zero(stock_levels):
    return (
        ", ".join(name for name, amount in _on_hand(stock_levels) if amount == 0)
        or "No bins are empty"
    )


def resolve_total_ingredient_units_on_hand(stock_levels):
    return str(sum(amount for _, amount in _on_hand(stock_levels)))


def cases_get_ingredient_case_quantity(rng, count):
    options = tuple(CASE_QUANTITIES)
    for _ in range(count):
        ingredient, supplier = rng.choice(options)
        yield {"ingredient_id": ingredient, "supplier_id": supplier}


def resolve_get_ingredient_case_quantity(ingredient_id, supplier_id):
    return f"{CASE_QUANTITIES[ingredient_id, supplier_id]} units per case"


PURCHASE_ORDERS = {
    "PO-1024": ("RICE", "open"),
    "PO-3126": ("FLOUR", "delayed"),
    "PO-3882": ("BEANS", "open"),
    "PO-4410": ("OATS", "open"),
}


def cases_record_supplier_delay(rng, count):
    for _ in range(count):
        order = rng.choice(tuple(PURCHASE_ORDERS))
        yield {"purchase_order_id": order, "ingredient_id": PURCHASE_ORDERS[order][0]}


def resolve_record_supplier_delay(ingredient_id, purchase_order_id):
    _, status = PURCHASE_ORDERS[purchase_order_id]
    if status == "delayed":
        return f"{ingredient_id} on purchase order {purchase_order_id} is already marked delayed."
    return f"Marked {ingredient_id} as delayed on purchase order {purchase_order_id}."


SCHEMA = Schema(
    id="food_ingredient_shortage",
    tools=(
        Tool(
            id="food_ingredient_shortage",
            names=(
                "report_flagged_ingredient",
                "acknowledge_flagged_ingredient",
                "report_ingredient_flag",
                "confirm_ingredient_flag",
                "identify_flagged_ingredient",
                "acknowledge_ingredient_marker",
                "return_flagged_ingredient",
                "report_specified_ingredient_flag",
                "confirm_flagged_item",
                "report_shortage_ingredient",
            ),
            descriptions=(
                "Report the specified ingredient as flagged.",
                "Acknowledge the supplied ingredient flag.",
                "Return the given ingredient as the flagged item.",
                "Confirm the ingredient identifier provided for flagging.",
                "Report which ingredient was supplied to be flagged.",
                "Acknowledge a flag for the named ingredient.",
                "Identify the ingredient supplied as the flagged item.",
                "Return a confirmation naming the flagged ingredient.",
                "Report the provided ingredient in a flag acknowledgment.",
                "Confirm the named ingredient as flagged without assessing stock.",
            ),
            parameters=(Parameter(names=("ingredient", "item")),),
        ),
        Tool(
            id="list_pantry_items_at_zero",
            names=("list_pantry_items_at_zero",),
            descriptions=(
                "List pantry items with no units left, regardless of recipe demand.",
            ),
            parameters=(Parameter(("stock_levels",)),),
        ),
        Tool(
            id="total_ingredient_units_on_hand",
            names=("total_ingredient_units_on_hand",),
            descriptions=("Sum the available units across ingredient categories.",),
            parameters=(Parameter(("stock_levels",)),),
        ),
        Tool(
            id="get_ingredient_case_quantity",
            names=("get_ingredient_case_quantity",),
            descriptions=("Find the number of units sold in one supplier case.",),
            parameters=(
                Parameter(("ingredient_id",)),
                Parameter(("supplier_id",)),
            ),
        ),
        Tool(
            id="record_supplier_delay",
            names=("record_supplier_delay",),
            descriptions=("Flag an ingredient delivery as delayed.",),
            parameters=(
                Parameter(("ingredient_id",)),
                Parameter(("purchase_order_id",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="shortage",
            traces=(
                (
                    User(
                        (
                            "Flag the ingredient whose available units are less than required: {options}.",
                            "Which ingredient needs restocking? Flag the one with fewer units on hand than needed: {options}.",
                            "Compare required and available units; flag the ingredient in shortage: {options}.",
                            "From {options}, flag the ingredient with less stock than needed.",
                            "Which ingredient has available units below its requirement? Flag it: {options}.",
                            "Flag the understocked ingredient based on these needs and inventories: {options}.",
                            "Review {options} and flag the ingredient whose supply falls short of demand.",
                            "Identify and flag the ingredient where units on hand are fewer than units required: {options}.",
                            "Find the ingredient needing more units and flag it: {options}.",
                            "Use {options} to flag the ingredient with an insufficient available quantity.",
                            "Which listed ingredient has a stock shortfall? Flag it using {options}.",
                            "Flag the ingredient for which the available count is below the needed count: {options}.",
                        )
                    ),
                    Call("food_ingredient_shortage"),
                    Assistant(("{result}", "Done. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="list_pantry_items_at_zero",
            traces=(
                (
                    User(
                        (
                            "Which pantry bins are completely empty, regardless of what the recipe calls for? {stock_levels}.",
                            "List just the ingredients with zero units on hand. Ignore the quantities needed: {stock_levels}.",
                        )
                    ),
                    Call("list_pantry_items_at_zero"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=stock_cases,
        ),
        Task(
            id="total_ingredient_units_on_hand",
            traces=(
                (
                    User(
                        (
                            "Add up all the units currently on hand. Do not include units needed for the recipe: {stock_levels}.",
                            "What is the combined pantry unit count from these stock lines: {stock_levels}? Sum only the on-hand amounts.",
                        )
                    ),
                    Call("total_ingredient_units_on_hand"),
                    Assistant(("{result} units",)),
                ),
            ),
            cases=stock_cases,
        ),
        Task(
            id="get_ingredient_case_quantity",
            traces=(
                (
                    User(
                        (
                            "How many units of {ingredient_id} are in one case from supplier {supplier_id}, according to the sample purchase catalog?",
                            "For sample vendor {supplier_id}, give the pack quantity for one case of {ingredient_id}.",
                        )
                    ),
                    Call("get_ingredient_case_quantity"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_get_ingredient_case_quantity,
        ),
        Task(
            id="record_supplier_delay",
            traces=(
                (
                    User(
                        (
                            "Delivery of item {ingredient_id} on sample purchase order {purchase_order_id} is late. Flag the delivery delay.",
                            "Mark the ingredient {ingredient_id} as delayed on demo order {purchase_order_id}.",
                        )
                    ),
                    Call("record_supplier_delay"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_record_supplier_delay,
        ),
    ),
)


SIMULATIONS = {
    "food_ingredient_shortage": (prepare, resolve),
    "list_pantry_items_at_zero": (direct_case, resolve_list_pantry_items_at_zero),
    "total_ingredient_units_on_hand": (
        direct_case,
        resolve_total_ingredient_units_on_hand,
    ),
    "get_ingredient_case_quantity": (direct_case, resolve_get_ingredient_case_quantity),
    "record_supplier_delay": (direct_case, resolve_record_supplier_delay),
}
