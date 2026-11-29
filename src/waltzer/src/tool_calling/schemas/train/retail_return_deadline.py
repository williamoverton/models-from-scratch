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

ORDERS = {
    f"R{2000 + i}": (date(2024, 1, 1) + timedelta(days=i * 7), 7 + i % 54)
    for i in range(80)
}


def cases(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(ORDERS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"order_id": case["order_id"]})


def resolve(order_id):
    purchase_date, window_days = ORDERS[order_id]
    return (purchase_date + timedelta(days=window_days)).isoformat()


LABEL_DATES = {
    "R2000": "2024-01-04",
    "R2001": "2024-01-10",
    "R2002": "2024-01-19",
    "R2003": "2024-01-24",
}
CATEGORY_WINDOWS = {
    "stationery": 30,
    "bedding": 45,
    "kitchenware": 28,
    "desk lamps": 21,
}
RETURN_DEPOTS = {
    "R2000": "Aster Depot, 14 Sample Lane, Basinwick",
    "R2001": "Lark Depot, 8 Example Row, North Quay",
    "R2002": "Aster Depot, 14 Sample Lane, Basinwick",
    "R2003": "Folio Depot, 21 Mockingbird Walk, Eastmere",
}


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_get_original_purchase_date(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(ORDERS))}


def get_original_purchase_date(order_id):
    return ORDERS[order_id][0].isoformat()


def cases_get_return_shipping_label_date(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(LABEL_DATES))}


def get_return_shipping_label_date(order_id):
    return LABEL_DATES[order_id]


def cases_lookup_return_window_for_category(rng, count):
    for _ in range(count):
        yield {"category_id": rng.choice(tuple(CATEGORY_WINDOWS))}


def lookup_return_window_for_category(category_id):
    return str(CATEGORY_WINDOWS[category_id])


def cases_lookup_return_address(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(RETURN_DEPOTS))}


def lookup_return_address(order_id):
    return RETURN_DEPOTS[order_id]


SCHEMA = Schema(
    id="retail_return_deadline",
    tools=(
        Tool(
            id="retail_return_deadline",
            names=(
                "lookup_return_deadline",
                "return_by_date",
                "get_order_return_deadline",
                "find_return_by_date",
                "retrieve_order_return_date",
                "calculate_order_return_deadline",
                "check_order_return_deadline",
                "get_return_cutoff_date",
                "lookup_order_return_by",
                "fetch_return_deadline",
            ),
            descriptions=(
                "Look up an order's return deadline in the sample records, calculated as purchase date plus its calendar-day window.",
                "Retrieve the return-by date for an order from its stored purchase date and return window.",
                "Find an order's return-by date using its recorded purchase date and calendar-day window.",
                "Get the return deadline for a sample order.",
                "Calculate an order's return deadline from its stored purchase date and return window.",
                "Fetch the date through which an order can be returned from the sample records.",
                "Look up the calendar date ending an order's stored return window.",
                "Retrieve an order's purchase date plus its return window in days.",
                "Determine the recorded order's return-by date.",
                "Check the return cutoff date for an order in the sample records.",
            ),
            parameters=(Parameter(names=("order_id", "order_reference")),),
        ),
        Tool(
            id="get_return_shipping_label_date",
            names=("get_return_shipping_label_date",),
            descriptions=("Read the date the return label was issued for an order.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="lookup_return_window_for_category",
            names=("lookup_return_window_for_category",),
            descriptions=("Return the standard return window in days for a category.",),
            parameters=(Parameter(("category_id",)),),
        ),
        Tool(
            id="get_original_purchase_date",
            names=("get_original_purchase_date",),
            descriptions=("Return the date on the original order receipt.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="lookup_return_address",
            names=("lookup_return_address",),
            descriptions=("Find the address of the return depot for an order.",),
            parameters=(Parameter(("order_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="deadline",
            traces=(
                (
                    User(
                        (
                            "What is the return deadline for order {order_id}?",
                            "Look up the return-by date for order {order_id}.",
                            "Find the return-by date for order {order_id}.",
                            "When is order {order_id} due to be returned?",
                            "Retrieve the return deadline for {order_id}.",
                            "Give me the return cutoff date for order {order_id}.",
                            "Check the sample records for the return-by date of {order_id}.",
                            "What date ends the return window for order {order_id}?",
                            "Calculate the recorded return deadline for {order_id}.",
                            "For order {order_id}, what is the last return date?",
                            "Get the return window cutoff for order {order_id}.",
                            "Please determine the return-by date of {order_id}.",
                        )
                    ),
                    Call("retail_return_deadline"),
                    Assistant(("The deadline is {result}.", "Return by {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_original_purchase_date",
            traces=(
                (
                    User(
                        (
                            "What date is printed on the original receipt for {order_id}? I do not need the return-by date.",
                            "Look up the purchase date recorded for order {order_id}, before any return-window days are added.",
                        )
                    ),
                    Call("get_original_purchase_date"),
                    Assistant(("The purchase date was {result}.", "{result}")),
                ),
            ),
            cases=cases_get_original_purchase_date,
        ),
        Task(
            id="get_return_shipping_label_date",
            traces=(
                (
                    User(
                        (
                            "What date was the return shipping label for {order_id} issued?",
                            "Give the label issuance date recorded on order {order_id}, not the return cutoff.",
                        )
                    ),
                    Call("get_return_shipping_label_date"),
                    Assistant(("The label was issued on {result}.", "{result}")),
                ),
            ),
            cases=cases_get_return_shipping_label_date,
        ),
        Task(
            id="lookup_return_window_for_category",
            traces=(
                (
                    User(
                        (
                            "What is the standard return window in days for {category_id}?",
                            "For products categorized as {category_id}, look up the number of calendar days in the return policy.",
                        )
                    ),
                    Call("lookup_return_window_for_category"),
                    Assistant(
                        ("The category has a {result}-day return window.", "{result}")
                    ),
                ),
            ),
            cases=cases_lookup_return_window_for_category,
        ),
        Task(
            id="lookup_return_address",
            traces=(
                (
                    User(
                        (
                            "Which depot address is listed for returns of order {order_id}?",
                            "Read the sample record for {order_id} and tell me where its return package should be sent.",
                        )
                    ),
                    Call("lookup_return_address"),
                    Assistant(("Return depot: {result}.", "{result}")),
                ),
            ),
            cases=cases_lookup_return_address,
        ),
    ),
)


SIMULATIONS = {
    "retail_return_deadline": (prepare, resolve),
    "get_original_purchase_date": (prepare, get_original_purchase_date),
    "get_return_shipping_label_date": (prepare, get_return_shipping_label_date),
    "lookup_return_window_for_category": (
        prepare_direct,
        lookup_return_window_for_category,
    ),
    "lookup_return_address": (prepare, lookup_return_address),
}
