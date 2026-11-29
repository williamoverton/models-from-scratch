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


PAYMENTS = {
    "O-2101": "paid",
    "O-2102": "pending",
    "O-2103": "failed",
    "O-2104": "refunded",
    "O-2105": "paid",
    "O-2106": "pending",
    "O-2107": "failed",
    "O-2108": "refunded",
    "O-2109": "paid",
    "O-2110": "pending",
}


def cases(rng, count):
    for _ in range(count):
        yield {"order": rng.choice(tuple(PAYMENTS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(order):
    return f"{order}: {PAYMENTS[order]}"


INVOICE_RECORDS = {  # (payment method, scheduled due date)
    "O-2101": ("credit card", "2026-05-01"),
    "O-2102": ("bank transfer", "2026-05-15"),
    "O-2103": ("debit card", "2026-05-21"),
    "O-2104": ("digital wallet", "2026-06-05"),
    "O-2105": ("bank transfer", "2026-06-11"),
    "O-2106": ("paper check", "2026-06-19"),
    "O-2107": ("credit card", "2026-07-02"),
    "O-2108": ("digital wallet", "2026-07-11"),
    "O-2109": ("debit card", "2026-07-24"),
    "O-2110": ("bank transfer", "2026-08-01"),
}


def invoice_cases(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(INVOICE_RECORDS))}


def resolve_method(order_id):
    return INVOICE_RECORDS[order_id][0]


def resolve_invoice_due(order_id):
    return INVOICE_RECORDS[order_id][1]


def reference_cases(rng, count):
    for _ in range(count):
        digits = f"{rng.randrange(1000000):06d}"
        yield {
            "payment_reference": rng.choice(
                (
                    f"PAY-{digits}",
                    f"pay-{digits}",
                    f"PAY-{digits[1:]}",
                    f"PAY-X{digits[1:]}",
                )
            )
        }


def resolve_reference(payment_reference):
    digits = payment_reference.removeprefix("PAY-")
    valid = (
        len(payment_reference) == 10
        and len(digits) == 6
        and digits.isascii()
        and digits.isdecimal()
    )
    return "valid" if valid else "invalid"


def balance_cases(rng, count):
    for _ in range(count):
        total = rng.randint(500, 100000)
        paid = rng.choice((0, total, rng.randint(1, total - 1)))
        yield {
            "invoice_total": f"{total // 100}.{total % 100:02d}",
            "amount_paid": f"{paid // 100}.{paid % 100:02d}",
        }


def resolve_balance(invoice_total, amount_paid):
    from decimal import Decimal

    return f"{Decimal(invoice_total) - Decimal(amount_paid):.2f}"


SCHEMA = Schema(
    id="orders_payment_status_lookup",
    tools=(
        Tool(
            id="orders_payment_status_lookup",
            names=(
                "get_payment_status",
                "lookup_order_payment",
                "find_sample_payment_status",
                "get_sample_order_payment",
                "lookup_sample_payment",
                "read_sample_payment_status",
                "retrieve_order_payment_status",
                "query_sample_order_payment",
                "check_sample_payment_status",
                "report_sample_order_payment",
            ),
            descriptions=(
                "Look up an order's payment status in the sample registry.",
                "Find a sample order's payment status by ID.",
                "Retrieve the payment status for an order from the sample registry.",
                "Report the sample payment state for the supplied order ID.",
                "Query the sample registry for an order's payment status.",
                "Read a sample order's payment status using its ID.",
                "Return the sample registry's payment status for the given order.",
                "Find the recorded sample payment state of an order.",
                "Get an order's payment status from the sample data.",
                "Retrieve the sample payment record identified by order ID.",
            ),
            parameters=(Parameter(names=("order", "order_id")),),
        ),
        Tool(
            id="lookup_order_payment_method",
            names=("lookup_order_payment_method",),
            descriptions=("Read the recorded payment method for a sample order.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="find_invoice_due_date",
            names=("find_invoice_due_date",),
            descriptions=("Look up the scheduled due date of the order's invoice.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="validate_payment_reference_format",
            names=("validate_payment_reference_format",),
            descriptions=(
                "Check the syntax of a payment reference without querying the payment registry.",
            ),
            parameters=(Parameter(("payment_reference",)),),
        ),
        Tool(
            id="calculate_remaining_invoice_balance",
            names=("calculate_remaining_invoice_balance",),
            descriptions=(
                "Subtract recorded payments from an invoice total and return the dollar difference.",
            ),
            parameters=(Parameter(("invoice_total",)), Parameter(("amount_paid",))),
        ),
    ),
    tasks=(
        Task(
            id="payment",
            traces=(
                (
                    User(
                        (
                            "Look up the payment status of order {order} in the sample registry.",
                            "What is the sample payment status for {order}?",
                            "Check the sample registry for order {order}'s payment status.",
                            "Please retrieve the payment state recorded for {order} in the sample data.",
                            "In the sample registry, what payment status is listed for order {order}?",
                            "Find the sample payment record for {order} and report its status.",
                            "Could you look up {order} in the sample payment registry?",
                            "Report the payment status associated with order {order} in the sample registry.",
                            "What does the sample registry say about payment for {order}?",
                            "Query the sample payment data for the status of order {order}.",
                            "Give me the recorded sample payment status of {order}.",
                            "For order {order}, retrieve its payment status from the sample registry.",
                        )
                    ),
                    Call("orders_payment_status_lookup"),
                    Assistant(
                        (
                            "The payment registry reports {result}.",
                            "Payment status: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="method",
            traces=(
                (
                    User(
                        (
                            "Which payment method is on file for sample order {order_id}? Do not include payment status or account details.",
                            "For example order {order_id}, tell me how payment was made, not whether it cleared.",
                        )
                    ),
                    Call("lookup_order_payment_method"),
                    Assistant(
                        (
                            "Payment method: {result}.",
                            "The recorded method is {result}.",
                        )
                    ),
                ),
            ),
            cases=invoice_cases,
        ),
        Task(
            id="invoice_due",
            traces=(
                (
                    User(
                        (
                            "When is the invoice for sample order {order_id} due?",
                            "Give the scheduled payment deadline on {order_id}'s invoice, not the current payment status.",
                        )
                    ),
                    Call("find_invoice_due_date"),
                    Assistant(("Invoice due date: {result}.",)),
                ),
            ),
            cases=invoice_cases,
        ),
        Task(
            id="reference",
            traces=(
                (
                    User(
                        (
                            "Is {payment_reference} formatted as PAY- followed by exactly six ASCII digits? Check syntax only.",
                            "Does the sample reference {payment_reference} match our uppercase PAY- prefix and six-digit rule? Do not look up a payment.",
                        )
                    ),
                    Call("validate_payment_reference_format"),
                    Assistant(("The reference format is {result}.",)),
                ),
            ),
            cases=reference_cases,
        ),
        Task(
            id="balance",
            traces=(
                (
                    User(
                        (
                            "The invoice totals ${invoice_total} and ${amount_paid} has been paid. How much remains?",
                            "Subtract the ${amount_paid} received from the ${invoice_total} invoice. Give the remaining balance in dollars.",
                        )
                    ),
                    Call("calculate_remaining_invoice_balance"),
                    Assistant(("Remaining balance: ${result}.",)),
                ),
            ),
            cases=balance_cases,
        ),
    ),
)


SIMULATIONS = {
    "orders_payment_status_lookup": (prepare, resolve),
    "lookup_order_payment_method": (prepare, resolve_method),
    "find_invoice_due_date": (prepare, resolve_invoice_due),
    "validate_payment_reference_format": (prepare, resolve_reference),
    "calculate_remaining_invoice_balance": (prepare, resolve_balance),
}
