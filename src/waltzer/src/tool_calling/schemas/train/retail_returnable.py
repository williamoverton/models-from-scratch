from datetime import date, timedelta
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
        today = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
        window = rng.randrange(10, 45)
        ages = [
            rng.randrange(window + 1),
            window + rng.randrange(1, 20),
            window + rng.randrange(20, 40),
        ]
        rng.shuffle(ages)
        ids = rng.sample(range(1000, 9999), 3)
        yield {
            "today": today.isoformat(),
            "window": str(window),
            "orders": "; ".join(
                f"R{n}: {(today - timedelta(days=age)).isoformat()}"
                for n, age in zip(ids, ages)
            ),
            "winner": f"R{ids[ages.index(min(ages))]}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"order_id": case["winner"]})


def resolve(order_id):
    return f"Returnable order selected: {order_id}."


RETURN_INSPECTIONS = {
    "R4120": (("notebook", "pen set"), 2499),
    "R5270": (("label roll",), 6050),
    "R6380": ((), 1640),
    "R7135": (("mug", "saucer", "tea towel"), 3895),
}
RETURN_EXCLUSIONS = {
    "personalized prints": True,
    "kitchenware": False,
    "gift cards": True,
    "stationery": False,
}


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_calculate_purchase_age(rng, count):
    for _ in range(count):
        reference = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
        ages = rng.sample(range(91), 2)
        ids = rng.sample(range(1000, 9999), 2)
        orders = [
            (f"R{order}", (reference - timedelta(days=age)).isoformat())
            for order, age in zip(ids, ages)
        ]
        target, purchase = orders[0]
        rng.shuffle(orders)
        yield {
            "orders": "; ".join(f"{order}: {day}" for order, day in orders),
            "target_order": target,
            "purchase_date": purchase,
            "reference_date": reference.isoformat(),
        }


def prepare_calculate_purchase_age(*, task_id, case):
    return Decision(
        fields=case,
        arguments={
            "purchase_date": case["purchase_date"],
            "reference_date": case["reference_date"],
        },
    )


def calculate_purchase_age(purchase_date, reference_date):
    return str(
        (date.fromisoformat(reference_date) - date.fromisoformat(purchase_date)).days
    )


def cases_find_unopened_return_items(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(RETURN_INSPECTIONS))}


def find_unopened_return_items(order_id):
    return ", ".join(RETURN_INSPECTIONS[order_id][0]) or "none"


def cases_get_category_return_exclusion(rng, count):
    for _ in range(count):
        yield {"category_id": rng.choice(tuple(RETURN_EXCLUSIONS))}


def get_category_return_exclusion(category_id):
    return "excluded" if RETURN_EXCLUSIONS[category_id] else "not excluded"


def cases_preview_return_credit(rng, count):
    for _ in range(count):
        yield {
            "order_id": rng.choice(tuple(RETURN_INSPECTIONS)),
            "restocking_percent": str(rng.randint(2, 25)),
        }


def preview_return_credit(order_id, restocking_percent):
    subtotal = RETURN_INSPECTIONS[order_id][1]
    cents = (subtotal * (100 - int(restocking_percent)) + 50) // 100
    return f"${cents // 100}.{cents % 100:02d}"


SCHEMA = Schema(
    id="retail_returnable",
    tools=(
        Tool(
            id="retail_returnable",
            names=(
                "flag_returnable",
                "select_returnable_order",
                "report_returnable_order",
                "identify_returnable_order",
                "mark_returnable_order",
                "record_returnable_selection",
                "submit_returnable_order",
                "flag_order_as_returnable",
                "register_returnable_order",
                "choose_returnable_order",
            ),
            descriptions=(
                "Identify an order as returnable by its ID.",
                "Report the selected returnable order ID.",
                "Flag the specified order as returnable.",
                "Record the ID of the selected returnable order.",
                "Submit the order chosen as returnable.",
                "Mark an order as returnable by reference.",
                "Register the selected returnable order.",
                "Return the ID of the order identified as returnable.",
                "Capture the order selected for return eligibility.",
                "Provide the reference of the returnable order.",
            ),
            parameters=(Parameter(names=("order_id", "order_reference")),),
        ),
        Tool(
            id="find_unopened_return_items",
            names=("find_unopened_return_items",),
            descriptions=("List order items marked unopened on inspection.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="calculate_purchase_age",
            names=("calculate_purchase_age",),
            descriptions=(
                "Count calendar days from a purchase date to a reference date.",
            ),
            parameters=(Parameter(("purchase_date",)), Parameter(("reference_date",))),
        ),
        Tool(
            id="get_category_return_exclusion",
            names=("get_category_return_exclusion",),
            descriptions=(
                "Look up whether a product category is excluded from returns.",
            ),
            parameters=(Parameter(("category_id",)),),
        ),
        Tool(
            id="preview_return_credit",
            names=("preview_return_credit",),
            descriptions=("Estimate the credit after a restocking deduction.",),
            parameters=(Parameter(("order_id",)), Parameter(("restocking_percent",))),
        ),
    ),
    tasks=(
        Task(
            id="eligible",
            traces=(
                (
                    User(
                        (
                            "Today is {today}. A purchase is returnable through purchase date plus {window} calendar days, inclusive. Orders (ID: purchase date): {orders}. Flag the sole returnable order.",
                            "Using {today} as today and an inclusive {window}-day return deadline measured from purchase date, flag the only eligible order: {orders}.",
                            "As of {today}, flag the sole returnable order in {orders}; the deadline is purchase date plus {window} calendar days, inclusive.",
                            "Orders: {orders}. On {today}, select the only one still returnable through its purchase date plus {window} days inclusive.",
                            "Flag the unique eligible order among {orders} on {today}, using an inclusive deadline {window} calendar days after purchase.",
                            "With today {today}, identify and flag the only returnable purchase in {orders}; allow through purchase date plus {window} days inclusive.",
                            "Find the sole order in {orders} returnable on {today}; the {window}-calendar-day deadline after purchase is inclusive. Flag it.",
                            "Today: {today}. Purchases: {orders}. Flag the only order not past purchase date plus {window} calendar days, inclusive.",
                            "Select the one returnable order from {orders} as of {today}; its return deadline is {window} calendar days after purchase, inclusive.",
                            "For {today}, flag the sole eligible order in {orders}, counting through purchase date plus {window} calendar days inclusive.",
                            "Which order in {orders} is still returnable on {today}? Flag it; the deadline is purchase date plus {window} days inclusive.",
                            "Using {today} and {orders}, flag the one order within its inclusive return deadline of purchase date plus {window} calendar days.",
                        )
                    ),
                    Call("retail_returnable"),
                    Assistant(("{result}", "Selection: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_purchase_age",
            traces=(
                (
                    User(
                        (
                            "Purchase dates were {orders}. As of {reference_date}, how many calendar days old is order {target_order}?",
                            "Use the purchase date for {target_order} in this list ({orders}). How many calendar days have passed by {reference_date}?",
                        )
                    ),
                    Call("calculate_purchase_age"),
                    Assistant(("The order is {result} days old.", "{result}")),
                ),
            ),
            cases=cases_calculate_purchase_age,
        ),
        Task(
            id="find_unopened_return_items",
            traces=(
                (
                    User(
                        (
                            "Which items from {order_id} were marked unopened during inspection?",
                            "Read the inspection record for order {order_id}. Which of its items were still sealed?",
                        )
                    ),
                    Call("find_unopened_return_items"),
                    Assistant(("Unopened items: {result}.", "{result}")),
                ),
            ),
            cases=cases_find_unopened_return_items,
        ),
        Task(
            id="get_category_return_exclusion",
            traces=(
                (
                    User(
                        (
                            "Does the return policy exclude {category_id}?",
                            "Look up {category_id} and tell me whether this category is on the sample return exclusions list.",
                        )
                    ),
                    Call("get_category_return_exclusion"),
                    Assistant(("The category is {result}.", "{result}")),
                ),
            ),
            cases=cases_get_category_return_exclusion,
        ),
        Task(
            id="preview_return_credit",
            traces=(
                (
                    User(
                        (
                            "How much credit would order {order_id} receive after a {restocking_percent}% restocking deduction? Just preview it.",
                            "Look up the return value for {order_id}, subtract {restocking_percent}% for restocking, and quote the remaining credit without issuing it.",
                        )
                    ),
                    Call("preview_return_credit"),
                    Assistant(("Estimated credit: {result}.", "{result}")),
                ),
            ),
            cases=cases_preview_return_credit,
        ),
    ),
)


SIMULATIONS = {
    "retail_returnable": (prepare, resolve),
    "calculate_purchase_age": (prepare_calculate_purchase_age, calculate_purchase_age),
    "find_unopened_return_items": (prepare_direct, find_unopened_return_items),
    "get_category_return_exclusion": (prepare_direct, get_category_return_exclusion),
    "preview_return_credit": (prepare_direct, preview_return_credit),
}
