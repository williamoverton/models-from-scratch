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
        threshold = rng.randrange(30, 200)
        ids = rng.sample(range(1000, 9999), 3)
        amounts = [
            threshold + rng.randrange(1, 50),
            rng.randrange(threshold + 1),
            rng.randrange(threshold + 1),
        ]
        rng.shuffle(amounts)
        yield {
            "threshold": str(threshold),
            "orders": "; ".join(f"R{n}: ${amount}" for n, amount in zip(ids, amounts)),
            "winner": f"R{ids[amounts.index(max(amounts))]}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"order_id": case["winner"]})


def resolve(order_id):
    return f"Order selected for refund review: {order_id}."


REFUND_RECORDS = {
    "R4321": (("original card", "store credit"), "ordered in error"),
    "R5620": (("original card",), "damaged in transit"),
    "R7461": (("gift card balance",), "duplicate purchase"),
    "R3184": (("cash at counter", "store credit"), "wrong item supplied"),
}
SETTLEMENT_BATCHES = {
    "RB-14": (1999, 3412, 800),
    "RB-15": (560, 942, 3850, 599),
    "RB-16": (3120,),
    "RB-17": (1200, 3600),
}


def format_cents(cents):
    return f"${cents // 100}.{cents % 100:02d}"


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_calculate_refund_fee(rng, count):
    for _ in range(count):
        yield {
            "refund_amount": str(rng.randint(15, 350)),
            "fee_percent": str(rng.randint(2, 25)),
        }


def calculate_refund_fee(refund_amount, fee_percent):
    return format_cents(int(refund_amount) * int(fee_percent))


def cases_list_refund_payment_methods(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(REFUND_RECORDS))}


def list_refund_payment_methods(order_id):
    return ", ".join(REFUND_RECORDS[order_id][0])


def cases_get_refund_reason_code(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(REFUND_RECORDS))}


def get_refund_reason_code(order_id):
    return REFUND_RECORDS[order_id][1]


def cases_get_refund_batch_total(rng, count):
    for _ in range(count):
        yield {"batch_id": rng.choice(tuple(SETTLEMENT_BATCHES))}


def get_refund_batch_total(batch_id):
    return format_cents(sum(SETTLEMENT_BATCHES[batch_id]))


SCHEMA = Schema(
    id="retail_refund_review",
    tools=(
        Tool(
            id="retail_refund_review",
            names=(
                "flag_refund_review",
                "select_refund_order",
                "report_refund_review_order",
                "identify_order_for_refund_review",
                "mark_refund_order",
                "record_refund_review_selection",
                "submit_refund_review_order",
                "flag_order_for_refund_review",
                "register_refund_review_order",
                "choose_refund_review_order",
            ),
            descriptions=(
                "Report an order selected for refund review.",
                "Identify the order chosen for refund review.",
                "Flag the specified order for refund review.",
                "Record an order ID selected for refund review.",
                "Submit the chosen order for refund review.",
                "Mark a named order for refund review.",
                "Register the selected refund review order.",
                "Return the ID of the order selected for refund review.",
                "Capture the order chosen for refund review.",
                "Provide the order reference selected for refund review.",
            ),
            parameters=(Parameter(names=("order_id", "order_reference")),),
        ),
        Tool(
            id="calculate_refund_fee",
            names=("calculate_refund_fee",),
            descriptions=("Compute the restocking charge for a proposed refund.",),
            parameters=(Parameter(("refund_amount",)), Parameter(("fee_percent",))),
        ),
        Tool(
            id="list_refund_payment_methods",
            names=("list_refund_payment_methods",),
            descriptions=("Return refund methods allowed for an order.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="get_refund_reason_code",
            names=("get_refund_reason_code",),
            descriptions=("Read the saved reason for a refund request.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="get_refund_batch_total",
            names=("get_refund_batch_total",),
            descriptions=(
                "Return the combined refund amount across a settlement batch.",
            ),
            parameters=(Parameter(("batch_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="review",
            traces=(
                (
                    User(
                        (
                            "Refunds strictly above ${threshold} require review. Amounts by order: {orders}. Flag the sole order requiring review.",
                            "Select the only order with a refund exceeding ${threshold} for review: {orders}. Equality does not exceed the threshold.",
                            "Flag the sole refund strictly above ${threshold} for review: {orders}.",
                            "Which order in {orders} exceeds ${threshold}? Flag it for refund review; equality does not qualify.",
                            "Review threshold: ${threshold}, exclusive. Flag the only qualifying order from {orders}.",
                            "From {orders}, select for refund review the single order over ${threshold}, not equal to it.",
                            "Flag the unique order needing refund review: amounts must be greater than ${threshold}; {orders}.",
                            "Given {orders}, identify and flag the sole refund exceeding ${threshold} for review.",
                            "Refund review applies only above ${threshold}. Select the only matching order: {orders}.",
                            "Select the order for review whose refund is strictly greater than ${threshold}: {orders}.",
                            "For {orders}, flag the one order with a refund over ${threshold}; equal amounts are excluded.",
                            "Find the single order above the ${threshold} refund-review threshold and flag it: {orders}.",
                        )
                    ),
                    Call("retail_refund_review"),
                    Assistant(("{result}", "Selection: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_refund_fee",
            traces=(
                (
                    User(
                        (
                            "What would a {fee_percent}% restocking fee be on a proposed ${refund_amount} refund? Do not issue it.",
                            "Find just the restocking charge on ${refund_amount} at a fee rate of {fee_percent}%, without processing the refund.",
                        )
                    ),
                    Call("calculate_refund_fee"),
                    Assistant(("The fee would be {result}.", "{result}")),
                ),
            ),
            cases=cases_calculate_refund_fee,
        ),
        Task(
            id="list_refund_payment_methods",
            traces=(
                (
                    User(
                        (
                            "What refund methods are allowed for order {order_id}?",
                            "Check which ways a refund may be paid for {order_id}, without making a payment.",
                        )
                    ),
                    Call("list_refund_payment_methods"),
                    Assistant(("Allowed refund methods: {result}.", "{result}")),
                ),
            ),
            cases=cases_list_refund_payment_methods,
        ),
        Task(
            id="get_refund_reason_code",
            traces=(
                (
                    User(
                        (
                            "What reason was recorded on the refund request for order {order_id}?",
                            "Read the saved refund reason for {order_id} from the sample record.",
                        )
                    ),
                    Call("get_refund_reason_code"),
                    Assistant(("Recorded reason: {result}.", "{result}")),
                ),
            ),
            cases=cases_get_refund_reason_code,
        ),
        Task(
            id="get_refund_batch_total",
            traces=(
                (
                    User(
                        (
                            "How many dollars in refunds are in settlement batch {batch_id}?",
                            "Find the combined refund value for batch {batch_id} in the sample ledger.",
                        )
                    ),
                    Call("get_refund_batch_total"),
                    Assistant(("The batch totals {result}.", "{result}")),
                ),
            ),
            cases=cases_get_refund_batch_total,
        ),
    ),
)


SIMULATIONS = {
    "retail_refund_review": (prepare, resolve),
    "calculate_refund_fee": (prepare_direct, calculate_refund_fee),
    "list_refund_payment_methods": (prepare_direct, list_refund_payment_methods),
    "get_refund_reason_code": (prepare_direct, get_refund_reason_code),
    "get_refund_batch_total": (prepare_direct, get_refund_batch_total),
}
