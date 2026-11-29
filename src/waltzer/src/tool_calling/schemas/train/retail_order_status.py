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
    f"R{1000 + i}": ("processing", "shipped", "delivered", "cancelled")[i % 4]
    for i in range(80)
}


def cases(rng, count):
    for _ in range(count):
        order_id = rng.choice(tuple(ORDERS))
        yield {"order_id": order_id}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"order_id": case["order_id"]})


def resolve(order_id):
    return f"Order {order_id} has status {ORDERS[order_id]}."


ORDER_DETAILS = {
    "R1000": (
        "online",
        "gift card",
        "2 desk trays; 1 label roll",
        "2027-03-10 10:12 UTC",
    ),
    "R1001": ("in store", "debit card", "1 mug; 3 coasters", "2027-03-11 14:30 UTC"),
    "R1002": ("online", "credit card", "1 pen set", "2027-03-12 19:45 UTC"),
    "R1003": (
        "online",
        "gift card",
        "4 notebooks; 1 storage box",
        "2027-03-13 09:05 UTC",
    ),
    "R1004": ("in store", "cash", "2 storage boxes", "2027-03-14 16:23 UTC"),
    "R1005": (
        "in store",
        "credit card",
        "1 desk lamp; 2 bulbs",
        "2027-03-15 11:50 UTC",
    ),
}


def cases_get_order_channel(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(ORDER_DETAILS))}


def get_order_channel(order_id):
    return ORDER_DETAILS[order_id][0]


def cases_get_order_payment_method(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(ORDER_DETAILS))}


def get_order_payment_method(order_id):
    return ORDER_DETAILS[order_id][1]


def cases_list_order_line_items(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(ORDER_DETAILS))}


def list_order_line_items(order_id):
    return ORDER_DETAILS[order_id][2]


def cases_get_order_confirmation_timestamp(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(ORDER_DETAILS))}


def get_order_confirmation_timestamp(order_id):
    return ORDER_DETAILS[order_id][3]


SCHEMA = Schema(
    id="retail_order_status",
    tools=(
        Tool(
            id="retail_order_status",
            names=(
                "lookup_order_status",
                "check_order_state",
                "get_order_status",
                "fetch_order_status",
                "retrieve_order_state",
                "find_order_status",
                "read_order_status",
                "query_order_state",
                "get_recorded_order_status",
                "lookup_retail_order_state",
            ),
            descriptions=(
                "Look up an order's status in the sample order records.",
                "Retrieve the recorded status for an order ID.",
                "Get the stored status of a sample order.",
                "Find the recorded state associated with an order ID.",
                "Fetch an order's current recorded status from the sample records.",
                "Read the status recorded for a retail order.",
                "Query the sample records for an order's state.",
                "Return the stored status for the specified order.",
                "Check the recorded state of a sample order.",
                "Identify an order's status from its order reference.",
            ),
            parameters=(Parameter(names=("order_id", "order_reference")),),
        ),
        Tool(
            id="get_order_payment_method",
            names=("get_order_payment_method",),
            descriptions=("Return the payment method recorded for an order.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="get_order_channel",
            names=("get_order_channel",),
            descriptions=("Read whether an order was placed online or in store.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="list_order_line_items",
            names=("list_order_line_items",),
            descriptions=(
                "Return the line items on an order without fulfillment details.",
            ),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="get_order_confirmation_timestamp",
            names=("get_order_confirmation_timestamp",),
            descriptions=("Read the time an order confirmation was sent.",),
            parameters=(Parameter(("order_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="status",
            traces=(
                (
                    User(
                        (
                            "What is the status of order {order_id}?",
                            "Look up the recorded state of order {order_id}.",
                            "Check the recorded status of order {order_id}.",
                            "Find the sample record state for order {order_id}.",
                            "Please retrieve the status for {order_id}.",
                            "What state is order {order_id} recorded as?",
                            "Get the stored order status for {order_id}.",
                            "Show me the recorded status of {order_id}.",
                            "Could you check order {order_id} in the sample records?",
                            "Fetch the current recorded state of order {order_id}.",
                            "For order {order_id}, return its recorded status.",
                            "Query the order records for the state of {order_id}.",
                        )
                    ),
                    Call("retail_order_status"),
                    Assistant(("{result}", "Here is the status: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_order_channel",
            traces=(
                (
                    User(
                        (
                            "Was order {order_id} placed online or in a store?",
                            "Which sales channel is recorded on order {order_id}, the website or a physical shop?",
                        )
                    ),
                    Call("get_order_channel"),
                    Assistant(("It was placed {result}.", "{result}")),
                ),
            ),
            cases=cases_get_order_channel,
        ),
        Task(
            id="get_order_payment_method",
            traces=(
                (
                    User(
                        (
                            "What payment method is recorded for order {order_id}?",
                            "Look at the sample receipt for {order_id}. How did the buyer pay?",
                        )
                    ),
                    Call("get_order_payment_method"),
                    Assistant(("Payment method: {result}.", "{result}")),
                ),
            ),
            cases=cases_get_order_payment_method,
        ),
        Task(
            id="list_order_line_items",
            traces=(
                (
                    User(
                        (
                            "Which items and quantities are on order {order_id}?",
                            "Read the item lines for {order_id}, leaving out fulfillment information.",
                        )
                    ),
                    Call("list_order_line_items"),
                    Assistant(("Items on the order: {result}.", "{result}")),
                ),
            ),
            cases=cases_list_order_line_items,
        ),
        Task(
            id="get_order_confirmation_timestamp",
            traces=(
                (
                    User(
                        (
                            "At what date and time was order confirmation sent for {order_id}?",
                            "Read the timestamp of the confirmation notice for order {order_id}.",
                        )
                    ),
                    Call("get_order_confirmation_timestamp"),
                    Assistant(("Confirmation was sent at {result}.", "{result}")),
                ),
            ),
            cases=cases_get_order_confirmation_timestamp,
        ),
    ),
)


SIMULATIONS = {
    "retail_order_status": (prepare, resolve),
    "get_order_channel": (prepare, get_order_channel),
    "get_order_payment_method": (prepare, get_order_payment_method),
    "list_order_line_items": (prepare, list_order_line_items),
    "get_order_confirmation_timestamp": (prepare, get_order_confirmation_timestamp),
}
