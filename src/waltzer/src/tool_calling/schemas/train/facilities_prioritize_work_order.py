from collections import Counter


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
        ids = rng.sample([f"WO-{number}" for number in range(100, 200)], 3)
        severities = rng.sample(range(1, 6), 3)
        yield {
            "orders": ", ".join(
                f"{order}={severity}" for order, severity in zip(ids, severities)
            )
        }


def prepare(*, task_id, case):
    orders = (entry.split("=") for entry in case["orders"].split(", "))
    order, _ = max(orders, key=lambda entry: int(entry[1]))
    return Decision(fields=case, arguments={"order": order})


def resolve(order):
    return f"Prioritized work order: {order}."


_ORDER_DETAILS = {
    "WO-108": (2, "carpentry"),
    "WO-131": (9, "plumbing"),
    "WO-156": (4, "electrical"),
    "WO-184": (17, "painting"),
}


def _histogram_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(100, 200), rng.randint(3, 7))
        yield {"orders": ", ".join(f"WO-{order}={rng.randint(1, 5)}" for order in ids)}


def _age_cases(rng, count):
    for _ in range(count):
        yield {"order": rng.choice(tuple(_ORDER_DETAILS))}


def _trade_cases(rng, count):
    for _ in range(count):
        yield {"order_id": rng.choice(tuple(_ORDER_DETAILS))}


def _reference_cases(rng, count):
    for _ in range(count):
        yield {
            "site_code": rng.choice(("MWK", "GNB", "FOW")),
            "order_id": f"WO-{rng.randint(100, 199)}",
        }


def _summarize_work_order_severity(orders):
    severities = Counter(int(entry.split("=")[1]) for entry in orders.split(", "))
    return "; ".join(
        f"severity {level}: {severities[level]}" for level in sorted(severities)
    )


def _get_work_order_age(order):
    return f"{_ORDER_DETAILS[order][0]} days"


def _read_order_trade(order_id):
    return _ORDER_DETAILS[order_id][1]


def _format_work_order_reference(site_code, order_id):
    return f"{site_code}/{order_id}"


SCHEMA = Schema(
    id="facilities_prioritize_work_order",
    tools=(
        Tool(
            id="facilities_prioritize_work_order",
            names=(
                "prioritize_work_order",
                "mark_order_for_attention",
                "record_priority_order",
                "flag_priority_work_order",
                "report_priority_order",
                "mark_priority_work_order",
                "set_work_order_priority",
                "register_priority_order",
                "identify_priority_work_order",
                "record_order_for_attention",
            ),
            descriptions=(
                "Record a work order as the priority.",
                "Mark the specified work order for attention.",
                "Report the work order chosen as the priority.",
                "Flag a specified work order for attention.",
                "Record the identifier of the priority work order.",
                "Mark an order as the selected priority.",
                "Register a work order for priority attention.",
                "Return the work order designated as the priority.",
                "Identify the supplied work order as prioritized.",
                "Record which work order is marked for attention.",
            ),
            parameters=(Parameter(names=("order", "work_order_id")),),
        ),
        Tool(
            id="get_work_order_age",
            names=("get_work_order_age",),
            descriptions=("Look up the number of days since an order opened.",),
            parameters=(Parameter(("order",)),),
        ),
        Tool(
            id="summarize_work_order_severity",
            names=("summarize_work_order_severity",),
            descriptions=("Return a histogram of order severity scores.",),
            parameters=(Parameter(("orders",)),),
        ),
        Tool(
            id="read_order_trade",
            names=("read_order_trade",),
            descriptions=("Find the trade responsible for an order.",),
            parameters=(Parameter(("order_id",)),),
        ),
        Tool(
            id="format_work_order_reference",
            names=("format_work_order_reference",),
            descriptions=("Build a printable reference label for an order.",),
            parameters=(
                Parameter(("site_code",)),
                Parameter(("order_id",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="prioritize",
            traces=(
                (
                    User(
                        (
                            "Work orders and severity scores: {orders}. Higher scores mean greater severity. Prioritize the highest-severity order.",
                            "Choose the most severe work order from {orders}; severity increases with the numeric score.",
                            "From {orders}, prioritize the work order with the largest severity score; higher is more severe.",
                            "Which work order in {orders} has the highest severity? Higher scores indicate greater severity; prioritize it.",
                            "Select the most severe work order in {orders}, where larger numeric scores mean more severe.",
                            "Order severities are {orders}. Flag the order with the highest score as the priority; higher means more severe.",
                            "Prioritize one order from {orders}: choose the greatest score, since higher scores represent greater severity.",
                            "Given {orders}, identify the priority work order by maximum severity score, with higher meaning more severe.",
                            "Choose the highest-scoring work order in {orders} for priority attention; scores rise with severity.",
                            "Work orders: {orders}. Mark the most severe as priority, interpreting a higher score as greater severity.",
                            "Find and prioritize the order with the largest severity value in {orders}; a larger value indicates greater severity.",
                            "Among {orders}, which work order should be prioritized based on the highest score? Larger scores mean more severe.",
                        )
                    ),
                    Call("facilities_prioritize_work_order"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="summarize_work_order_severity",
            traces=(
                (
                    User(
                        (
                            "Here are work-order IDs and severity scores: {orders}. Give the count at each observed severity; don’t prioritize any order.",
                            "Tally the order counts by severity from {orders}, omitting severities not present and listing the rest in ascending order.",
                        )
                    ),
                    Call("summarize_work_order_severity"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_histogram_cases,
        ),
        Task(
            id="get_work_order_age",
            traces=(
                (
                    User(
                        (
                            "How many days has {order} been open in the sample maintenance log?",
                            "Give the elapsed days since {order} opened, using the demo order record.",
                        )
                    ),
                    Call("get_work_order_age"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_age_cases,
        ),
        Task(
            id="read_order_trade",
            traces=(
                (
                    User(
                        (
                            "Which trade is listed as responsible for {order_id} in the demo maintenance register?",
                            "Tell me the sample maintenance crew specialty assigned to order {order_id}.",
                        )
                    ),
                    Call("read_order_trade"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_trade_cases,
        ),
        Task(
            id="format_work_order_reference",
            traces=(
                (
                    User(
                        (
                            "For the printable label, put site {site_code} before order {order_id}, separated by a slash.",
                            "Construct the order reference with {site_code} first and {order_id} second, using SITE/ORDER format.",
                        )
                    ),
                    Call("format_work_order_reference"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_reference_cases,
        ),
    ),
)


SIMULATIONS = {
    "facilities_prioritize_work_order": (prepare, resolve),
    "summarize_work_order_severity": (direct_case, _summarize_work_order_severity),
    "get_work_order_age": (direct_case, _get_work_order_age),
    "read_order_trade": (direct_case, _read_order_trade),
    "format_work_order_reference": (direct_case, _format_work_order_reference),
}
