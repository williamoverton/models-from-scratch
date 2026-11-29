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
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(1000, 9999), 3)
        offsets = [rng.randint(-30, -1), 0, rng.randint(1, 30)]
        rng.shuffle(offsets)
        rows = [
            f"O-{order}|{today + timedelta(days=offset)}"
            for order, offset in zip(ids, offsets)
        ]
        rng.shuffle(rows)
        yield {"today": str(today), "orders": "; ".join(rows)}


def prepare(*, task_id, case):
    rows = [row.strip().split("|") for row in case["orders"].split(";")]
    order = next(
        order
        for order, promised in rows
        if date.fromisoformat(promised) < date.fromisoformat(case["today"])
    )
    return Decision(fields=case, arguments={"order": order})


def resolve(order):
    return f"Flagged order {order}"


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


DELIVERY_WINDOWS = {
    "O-2101": "09:00–11:00",
    "O-2102": "13:00–16:00",
    "O-2103": "10:30–14:30",
    "O-2104": "16:00–19:00",
    "O-2105": "08:00–12:00",
    "O-2106": "12:00–18:00",
}


def slippage_cases(rng, count):
    for _ in range(count):
        promised = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        actual = promised + timedelta(days=rng.randrange(15))
        yield {
            "promised_date": promised.isoformat(),
            "actual_delivery_date": actual.isoformat(),
        }


def resolve_slippage(promised_date, actual_delivery_date):
    return str(
        (
            date.fromisoformat(actual_delivery_date) - date.fromisoformat(promised_date)
        ).days
    )


def due_cases(rng, count):
    for _ in range(count):
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(1000, 9999), rng.randint(3, 5))
        rows = (
            f"O-{order}|{today + timedelta(days=rng.randint(-2, 2))}" for order in ids
        )
        yield {"today": today.isoformat(), "orders": "; ".join(rows)}


def resolve_due(orders, today):
    return str(sum(row.split("|")[1] == today for row in orders.split("; ")))


def window_cases(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(DELIVERY_WINDOWS))}


def resolve_window(order_id):
    return DELIVERY_WINDOWS[order_id]


def notice_cases(rng, count):
    for _ in range(count):
        promised = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        yield {
            "order_id": f"O-{rng.randrange(1000, 10000)}",
            "promised_date": promised.isoformat(),
        }


def resolve_notice(order_id, promised_date):
    return f"We’re sorry: order {order_id} has missed its promised delivery date of {promised_date}."


SCHEMA = Schema(
    id="orders_late_promised_date",
    tools=(
        Tool(
            id="orders_late_promised_date",
            names=(
                "flag_late",
                "flag_late_order",
                "flag_order_by_id",
                "flag_selected_order",
                "mark_order_flagged",
                "flag_supplied_order",
                "report_flagged_order",
                "flag_order_identifier",
                "mark_selected_order",
                "flag_chosen_order",
            ),
            descriptions=(
                "Flag the supplied order ID.",
                "Flag an order identified by ID.",
                "Report the given order as flagged.",
                "Flag the selected order using its ID.",
                "Return a flagged message for the supplied order.",
                "Mark the specified order ID as flagged.",
                "Report a flag for the order identified by the input.",
                "Flag an already selected order by its identifier.",
                "Return the supplied order ID in a flag message.",
                "Identify the provided order as flagged.",
            ),
            parameters=(Parameter(names=("order", "order_id")),),
        ),
        Tool(
            id="calculate_promised_date_slippage",
            names=("calculate_promised_date_slippage",),
            descriptions=(
                "Return the number of days between the promised date and the actual delivery date.",
            ),
            parameters=(
                Parameter(("promised_date",)),
                Parameter(("actual_delivery_date",)),
            ),
        ),
        Tool(
            id="count_orders_due_today",
            names=("count_orders_due_today",),
            descriptions=(
                "Count orders whose promised date is today without flagging any.",
            ),
            parameters=(Parameter(("orders",)), Parameter(("today",))),
        ),
        Tool(
            id="get_order_delivery_window",
            names=("get_order_delivery_window",),
            descriptions=("Return recorded delivery hours for an order ID.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="draft_overdue_order_notice",
            names=("draft_overdue_order_notice",),
            descriptions=(
                "Draft a message about a known overdue order without setting a flag.",
            ),
            parameters=(Parameter(("order_id",)), Parameter(("promised_date",))),
        ),
    ),
    tasks=(
        Task(
            id="late",
            traces=(
                (
                    User(
                        (
                            "Today is {today}. Flag the late order among these unshipped orders, listed as ID|promised date: {orders}. Late means the promised date is strictly before today.",
                            "Using {today} as today's date, flag the order whose promised date has passed in {orders}. Each entry is ID|promised date; all are unshipped, and a date of today is not late.",
                            "As of {today}, flag the unshipped order promised before today. Entries are ID|promised date: {orders}.",
                            "Which unshipped order is late on {today}? Flag the one with a promised date strictly earlier than today: {orders} (ID|promised date).",
                            "Flag the overdue order in {orders}; all are unshipped, fields are ID|promised date, and today is {today}. A promise for today is not late.",
                            "Given today's date {today}, flag the unshipped order with a promised date before today. The ID|promised date records are {orders}.",
                            "Review these unshipped orders as of {today}: {orders}. Each is ID|promised date; flag the order promised strictly before today.",
                            "Find and flag the late unshipped order in {orders}, formatted ID|promised date. Today is {today}; today's date itself does not count as late.",
                            "For {today}, flag the order whose promised date is earlier than today among these unshipped ID|promised date entries: {orders}.",
                            "All orders in {orders} are unshipped and listed as ID|promised date. Using {today} as today, flag the one with a past promised date.",
                            "Please flag the late order: today is {today}, all entries are unshipped, and {orders} uses ID|promised date. Late requires a date strictly before today.",
                            "With {today} as the current date, identify and flag the unshipped order already past its promise date in {orders} (ID|promised date).",
                        )
                    ),
                    Call("orders_late_promised_date"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="slippage",
            traces=(
                (
                    User(
                        (
                            "An order was promised for {promised_date} and delivered on {actual_delivery_date}. How many calendar days late was delivery? Do not flag it.",
                            "Compare the delivery date {actual_delivery_date} with the promised date {promised_date}. Give the delay in calendar days, counting on-time delivery as zero.",
                        )
                    ),
                    Call("calculate_promised_date_slippage"),
                    Assistant(
                        ("The delay was {result} days.", "{result} calendar days.")
                    ),
                ),
            ),
            cases=slippage_cases,
        ),
        Task(
            id="due",
            traces=(
                (
                    User(
                        (
                            "Today is {today}. How many of these orders are promised for today exactly? Entries are ID|promised date: {orders}. Do not flag anything.",
                            "Count the orders due on {today} in {orders} (ID|promised date), excluding those due earlier or later.",
                        )
                    ),
                    Call("count_orders_due_today"),
                    Assistant(("{result} orders are due today.",)),
                ),
            ),
            cases=due_cases,
        ),
        Task(
            id="window",
            traces=(
                (
                    User(
                        (
                            "Which delivery hours are listed for sample order {order_id}?",
                            "For {order_id}, give the recorded local delivery time window, not the promised date.",
                        )
                    ),
                    Call("get_order_delivery_window"),
                    Assistant(("Local delivery window: {result}.",)),
                ),
            ),
            cases=window_cases,
        ),
        Task(
            id="notice",
            traces=(
                (
                    User(
                        (
                            "Draft a short customer message for overdue order {order_id}, which was promised for {promised_date}. Do not send it or flag the order.",
                            "I need a draft apology about {order_id} missing its promised date of {promised_date}. Leave the order unchanged.",
                        )
                    ),
                    Call("draft_overdue_order_notice"),
                    Assistant(("Draft: {result}",)),
                ),
            ),
            cases=notice_cases,
        ),
    ),
)


SIMULATIONS = {
    "orders_late_promised_date": (prepare, resolve),
    "calculate_promised_date_slippage": (prepare_case, resolve_slippage),
    "count_orders_due_today": (prepare_case, resolve_due),
    "get_order_delivery_window": (prepare_case, resolve_window),
    "draft_overdue_order_notice": (prepare_case, resolve_notice),
}
