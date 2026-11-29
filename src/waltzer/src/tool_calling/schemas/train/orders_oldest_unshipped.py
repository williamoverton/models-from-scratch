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
        ids = rng.sample(range(1000, 9999), 3)
        days = rng.sample(range(365), 3)
        statuses = ["unshipped", "unshipped", "shipped"]
        rng.shuffle(statuses)
        rows = [
            f"O-{order_id}|{date(2026, 1, 1) + timedelta(days=day)}|{status}"
            for order_id, day, status in zip(ids, days, statuses)
        ]
        rng.shuffle(rows)
        yield {"orders": "; ".join(rows)}


def prepare(*, task_id, case):
    rows = [row.strip().split("|") for row in case["orders"].split(";")]
    order = min(
        (placed, order) for order, placed, status in rows if status == "unshipped"
    )[1]
    return Decision(fields=case, arguments={"order": order})


def resolve(order):
    return f"Flagged order {order}"


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


FULFILLMENT_PRIORITIES = {
    "O-2101": "standard",
    "O-2102": "expedited",
    "O-2103": "scheduled",
    "O-2104": "expedited",
    "O-2105": "standard",
    "O-2106": "scheduled",
}


def backlog_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(1000, 9999), rng.randint(3, 6))
        placed = rng.sample(range(365), len(ids))
        rows = (
            f"O-{order}|{date(2026, 1, 1) + timedelta(days=day)}|{rng.choice(('shipped', 'unshipped'))}"
            for order, day in zip(ids, placed)
        )
        yield {"orders": "; ".join(rows)}


def resolve_backlog(orders):
    return str(sum(row.endswith("|unshipped") for row in orders.split("; ")))


def age_cases(rng, count):
    for _ in range(count):
        today = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        placed = today - timedelta(days=rng.randint(0, 180))
        yield {"placement_date": placed.isoformat(), "today": today.isoformat()}


def resolve_age(placement_date, today):
    return str((date.fromisoformat(today) - date.fromisoformat(placement_date)).days)


def dispatch_cases(rng, count):
    for _ in range(count):
        since = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        ids = rng.sample(range(1000, 9999), rng.randint(3, 6))
        rows = (
            f"O-{order}|{since + timedelta(days=rng.randint(-10, 10))}" for order in ids
        )
        yield {"dispatch_records": "; ".join(rows), "since_date": since.isoformat()}


def resolve_dispatch(dispatch_records, since_date):
    rows = (row.split("|") for row in dispatch_records.split("; "))
    return (
        ", ".join(sorted(order for order, day in rows if day >= since_date)) or "none"
    )


def priority_cases(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(FULFILLMENT_PRIORITIES))}


def resolve_priority(order_id):
    return FULFILLMENT_PRIORITIES[order_id]


SCHEMA = Schema(
    id="orders_oldest_unshipped",
    tools=(
        Tool(
            id="orders_oldest_unshipped",
            names=(
                "flag_order",
                "flag_selected_order",
                "flag_order_by_id",
                "flag_supplied_order",
                "mark_order_flagged",
                "report_flagged_order",
                "flag_order_identifier",
                "mark_selected_order",
                "flag_chosen_order",
                "report_order_flag",
            ),
            descriptions=(
                "Flag the supplied order ID.",
                "Flag an order identified by its ID.",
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
            id="calculate_order_age_days",
            names=("calculate_order_age_days",),
            descriptions=("Return elapsed days from a supplied placement date.",),
            parameters=(Parameter(("placement_date",)), Parameter(("today",))),
        ),
        Tool(
            id="count_unshipped_backlog",
            names=("count_unshipped_backlog",),
            descriptions=("Count unshipped orders without selecting or flagging one.",),
            parameters=(Parameter(("orders",)),),
        ),
        Tool(
            id="list_recently_shipped_order_ids",
            names=("list_recently_shipped_order_ids",),
            descriptions=(
                "List identifiers for orders dispatched within a specified time window.",
            ),
            parameters=(Parameter(("dispatch_records",)), Parameter(("since_date",))),
        ),
        Tool(
            id="get_order_fulfillment_priority",
            names=("get_order_fulfillment_priority",),
            descriptions=(
                "Retrieve the assigned fulfillment priority, not the placement date or backlog flag.",
            ),
            parameters=(Parameter(("order_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="oldest",
            traces=(
                (
                    User(
                        (
                            "Flag the oldest unshipped order by placement date. Entries are ID|placement date|status: {orders}.",
                            "From {orders}, flag the unshipped order with the earliest placement date. Each entry is ID|placement date|status.",
                            "Which unshipped order was placed first? Flag it from these ID|placement date|status records: {orders}.",
                            "Review {orders}, formatted ID|placement date|status, and flag the earliest placed order that remains unshipped.",
                            "Flag the oldest by placement date among the unshipped orders in {orders}. Fields are ID|placement date|status.",
                            "Using the ID|placement date|status entries {orders}, flag the unshipped order with the earliest date.",
                            "Find and flag the earliest placed unshipped order: {orders}. Each entry gives ID|placement date|status.",
                            "Please flag the oldest order still unshipped in this list, based on placement date: {orders} (ID|placement date|status).",
                            "In {orders}, each record is ID|placement date|status. Exclude shipped orders and flag the earliest remaining one.",
                            "Which order should be flagged as the oldest unshipped? Use placement dates in {orders}, where fields are ID|placement date|status.",
                            "Select and flag the unshipped order placed earliest from these records: {orders}. Their format is ID|placement date|status.",
                            "Among the ID|placement date|status records {orders}, flag the unshipped order with the oldest placement date.",
                        )
                    ),
                    Call("orders_oldest_unshipped"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="backlog",
            traces=(
                (
                    User(
                        (
                            "Orders (ID|placement date|status): {orders}. What is the unshipped backlog count? Do not flag any order.",
                            "How many records in {orders} are still unshipped? The fields are ID|placement date|status. Give a count only.",
                        )
                    ),
                    Call("count_unshipped_backlog"),
                    Assistant(
                        (
                            "{result} orders remain unshipped.",
                            "Unshipped backlog: {result} orders.",
                        )
                    ),
                ),
            ),
            cases=backlog_cases,
        ),
        Task(
            id="age",
            traces=(
                (
                    User(
                        (
                            "An order was placed on {placement_date}. Today is {today}. How many calendar days have passed?",
                            "As of {today}, give the age in days of an order placed on {placement_date}.",
                        )
                    ),
                    Call("calculate_order_age_days"),
                    Assistant(("The order is {result} days old.",)),
                ),
            ),
            cases=age_cases,
        ),
        Task(
            id="dispatch",
            traces=(
                (
                    User(
                        (
                            "From these ID|dispatch date records, list the order IDs dispatched on or after {since_date}: {dispatch_records}.",
                            "Which order IDs in {dispatch_records} shipped since {since_date}, including that date? Fields are ID|dispatch date.",
                        )
                    ),
                    Call("list_recently_shipped_order_ids"),
                    Assistant(("Dispatch matches: {result}.",)),
                ),
            ),
            cases=dispatch_cases,
        ),
        Task(
            id="priority",
            traces=(
                (
                    User(
                        (
                            "What fulfillment priority is recorded for sample order {order_id}?",
                            "Read the assigned processing priority for {order_id}, not its placement date or shipping status.",
                        )
                    ),
                    Call("get_order_fulfillment_priority"),
                    Assistant(("Assigned priority: {result}.",)),
                ),
            ),
            cases=priority_cases,
        ),
    ),
)


SIMULATIONS = {
    "orders_oldest_unshipped": (prepare, resolve),
    "count_unshipped_backlog": (prepare_case, resolve_backlog),
    "calculate_order_age_days": (prepare_case, resolve_age),
    "list_recently_shipped_order_ids": (prepare_case, resolve_dispatch),
    "get_order_fulfillment_priority": (prepare_case, resolve_priority),
}
