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
        threshold = rng.randrange(5, 50)
        ids = rng.sample(range(100, 999), 4)
        quantities = [
            rng.randrange(threshold),
            threshold + rng.randrange(20),
            threshold + rng.randrange(20),
            threshold + rng.randrange(20),
        ]
        rng.shuffle(quantities)
        yield {
            "threshold": str(threshold),
            "items": "; ".join(f"I{n}: {q}" for n, q in zip(ids, quantities)),
            "winner": f"I{ids[quantities.index(min(quantities))]}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"item_id": case["winner"]})


def resolve(item_id):
    return f"Low-stock item selected: {item_id}."


PACK_SIZES = {"I104": 24, "I205": 6, "I306": 12, "I411": 30, "I512": 8}
ON_HAND = {
    "north": {"I104": 3, "I205": 12, "I306": 10, "I411": 0, "I512": 0},
    "east": {"I104": 6, "I205": 0, "I306": 0, "I411": 30, "I512": 0},
    "west": {"I104": 26, "I205": 0, "I306": 1, "I411": 0, "I512": 6},
}
SCHEDULED_RECEIPTS = {
    ("north", "I104"): (("2027-03-22", 48), ("2027-03-29", 24)),
    ("north", "I205"): (("2027-03-19", 18),),
    ("east", "I411"): (("2027-03-24", 60),),
    ("west", "I512"): (("2027-03-18", 16),),
}


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_lookup_reorder_pack_size(rng, count):
    for _ in range(count):
        ids = rng.sample(tuple(PACK_SIZES), 3)
        threshold = rng.randint(3, 12)
        quantities = [
            rng.randrange(threshold),
            threshold + rng.randrange(10),
            threshold + rng.randrange(10),
        ]
        items = list(zip(ids, quantities))
        rng.shuffle(items)
        yield {
            "items": "; ".join(f"{sku}: {qty}" for sku, qty in items),
            "threshold": str(threshold),
            "item_id": ids[0],
        }


def prepare_lookup_reorder_pack_size(*, task_id, case):
    return Decision(fields=case, arguments={"item_id": case["item_id"]})


def lookup_reorder_pack_size(item_id):
    return str(PACK_SIZES[item_id])


def cases_estimate_stockout_day(rng, count):
    for _ in range(count):
        yield {
            "item_id": rng.choice(tuple(PACK_SIZES)),
            "daily_usage": str(rng.randint(1, 12)),
        }


def estimate_stockout_day(item_id, daily_usage):
    stock = sum(warehouse[item_id] for warehouse in ON_HAND.values())
    usage = int(daily_usage)
    return str((stock + usage - 1) // usage)


def cases_list_inbound_inventory(rng, count):
    for _ in range(count):
        if rng.randrange(4):
            warehouse_id, item_id = rng.choice(tuple(SCHEDULED_RECEIPTS))
        else:
            warehouse_id, item_id = (
                rng.choice(tuple(ON_HAND)),
                rng.choice(tuple(PACK_SIZES)),
            )
        yield {"item_id": item_id, "warehouse_id": warehouse_id}


def list_inbound_inventory(item_id, warehouse_id):
    receipts = SCHEDULED_RECEIPTS.get((warehouse_id, item_id), ())
    return "; ".join(f"{day}: {quantity} units" for day, quantity in receipts) or "none"


def cases_count_stocked_skus(rng, count):
    for _ in range(count):
        yield {"warehouse_id": rng.choice(tuple(ON_HAND))}


def count_stocked_skus(warehouse_id):
    return str(sum(quantity > 0 for quantity in ON_HAND[warehouse_id].values()))


SCHEMA = Schema(
    id="purchasing_low_stock",
    tools=(
        Tool(
            id="purchasing_low_stock",
            names=(
                "flag_low_stock",
                "select_low_stock_item",
                "report_low_stock_item",
                "identify_selected_low_stock",
                "record_low_stock_selection",
                "show_low_stock_item",
                "report_selected_item",
                "mark_low_stock_item",
                "return_low_stock_selection",
                "note_low_stock_item",
            ),
            descriptions=(
                "Report an item selected as low stock.",
                "Identify a selected low-stock item by ID.",
                "Return the identifier of the item selected as low stock.",
                "Report the selected low-stock product.",
                "Mark the specified item as the low-stock selection.",
                "Show which item was selected for low stock.",
                "Record an item ID as the low-stock selection.",
                "Return the selected low-stock item identifier.",
                "Note the item identified as low stock.",
                "Report the product selected for low stock by ID.",
            ),
            parameters=(Parameter(names=("item_id", "product_id")),),
        ),
        Tool(
            id="lookup_reorder_pack_size",
            names=("lookup_reorder_pack_size",),
            descriptions=("Return the purchasing pack multiple for a stocked item.",),
            parameters=(Parameter(("item_id",)),),
        ),
        Tool(
            id="estimate_stockout_day",
            names=("estimate_stockout_day",),
            descriptions=(
                "Estimate when an item's stock runs out at its daily usage rate.",
            ),
            parameters=(Parameter(("item_id",)), Parameter(("daily_usage",))),
        ),
        Tool(
            id="list_inbound_inventory",
            names=("list_inbound_inventory",),
            descriptions=("Show scheduled receipts of a stocked item.",),
            parameters=(Parameter(("item_id",)), Parameter(("warehouse_id",))),
        ),
        Tool(
            id="count_stocked_skus",
            names=("count_stocked_skus",),
            descriptions=(
                "Count products with positive on-hand stock at a warehouse.",
            ),
            parameters=(Parameter(("warehouse_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="low",
            traces=(
                (
                    User(
                        (
                            "Stock is low when strictly below {threshold} units. Item quantities: {items}. Flag the sole low-stock item.",
                            "Select the only item below {threshold} units from {items}; equality is not low stock.",
                            "Which item in {items} is strictly below the {threshold}-unit threshold? Flag that item.",
                            "Identify the sole low-stock item in {items}; low means fewer than {threshold} units.",
                            "Report the item ID with stock under {threshold} units: {items}. Equality does not count.",
                            "From {items}, flag the one item whose quantity is less than {threshold}.",
                            "Quantities are {items}. Select the only item below {threshold} units, not equal to it.",
                            "Find the low-stock item among {items}, using a strict cutoff of {threshold} units.",
                            "Which ID in {items} has fewer than {threshold} units? Mark it low stock.",
                            "Given {items}, report the sole item under the {threshold}-unit limit; equal is not low.",
                            "Pick the item with quantity strictly less than {threshold} from {items}.",
                            "Flag the unique item below {threshold} units in this inventory: {items}.",
                        )
                    ),
                    Call("purchasing_low_stock"),
                    Assistant(("{result}", "Selection: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="lookup_reorder_pack_size",
            traces=(
                (
                    User(
                        (
                            "On-hand stock: {items}. How many units are in a reorder pack of the only SKU below {threshold} units?",
                            "Of these counts ({items}), one is strictly under {threshold}. Find the units in one purchasing pack for that SKU.",
                        )
                    ),
                    Call("lookup_reorder_pack_size"),
                    Assistant(
                        ("One reorder pack contains {result} units.", "{result}")
                    ),
                ),
            ),
            cases=cases_lookup_reorder_pack_size,
        ),
        Task(
            id="estimate_stockout_day",
            traces=(
                (
                    User(
                        (
                            "If we use {daily_usage} units of {item_id} daily, on which day will total recorded stock run out? Count the first day as day 1.",
                            "Use all warehouses’ on-hand stock for {item_id} and assume no new receipts. On what day will the supply run out at {daily_usage} units per day?",
                        )
                    ),
                    Call("estimate_stockout_day"),
                    Assistant(("Stock runs out on day {result}.", "{result}")),
                ),
            ),
            cases=cases_estimate_stockout_day,
        ),
        Task(
            id="list_inbound_inventory",
            traces=(
                (
                    User(
                        (
                            "What receipt dates and quantities are scheduled for {item_id} at the {warehouse_id} warehouse?",
                            "Check the sample inbound schedule for {warehouse_id}: when is {item_id} due and how many units are due?",
                        )
                    ),
                    Call("list_inbound_inventory"),
                    Assistant(("Scheduled receipts: {result}.", "{result}")),
                ),
            ),
            cases=cases_list_inbound_inventory,
        ),
        Task(
            id="count_stocked_skus",
            traces=(
                (
                    User(
                        (
                            "How many different SKUs at the {warehouse_id} warehouse have at least one unit on hand?",
                            "Count the item IDs with positive on-hand inventory at {warehouse_id}, not the total number of units.",
                        )
                    ),
                    Call("count_stocked_skus"),
                    Assistant(("There are {result} stocked SKUs.", "{result}")),
                ),
            ),
            cases=cases_count_stocked_skus,
        ),
    ),
)


SIMULATIONS = {
    "purchasing_low_stock": (prepare, resolve),
    "lookup_reorder_pack_size": (
        prepare_lookup_reorder_pack_size,
        lookup_reorder_pack_size,
    ),
    "estimate_stockout_day": (prepare_direct, estimate_stockout_day),
    "list_inbound_inventory": (prepare_direct, list_inbound_inventory),
    "count_stocked_skus": (prepare_direct, count_stocked_skus),
}
