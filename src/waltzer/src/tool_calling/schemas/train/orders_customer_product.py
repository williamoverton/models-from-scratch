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
        customer, other_customer = rng.sample(
            ("Avery", "Blair", "Casey", "Devon", "Emery", "Finley"), 2
        )
        product, other_product = rng.sample(
            ("mug", "lamp", "notebook", "bottle", "clock", "vase"), 2
        )
        ids = rng.sample(range(1000, 9999), 3)
        rows = [
            (ids[0], customer, product),
            (ids[1], customer, other_product),
            (ids[2], other_customer, product),
        ]
        rng.shuffle(rows)
        yield {
            "customer": customer,
            "product": product,
            "orders": "; ".join(
                f"O-{order}|{name}|{item}" for order, name, item in rows
            ),
        }


def prepare(*, task_id, case):
    rows = [row.strip().split("|") for row in case["orders"].split(";")]
    order = next(
        order
        for order, customer, product in rows
        if customer == case["customer"] and product == case["product"]
    )
    return Decision(fields=case, arguments={"order": order})


def resolve(order):
    return f"Selected order {order}"


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


INVENTORY_CODES = {
    "mug": "H-142",
    "lamp": "L-273",
    "notebook": "P-442",
    "bottle": "K-193",
    "clock": "H-501",
    "vase": "D-231",
}
BILLING_ALIASES = {
    "Avery": "Sample Account Cedar",
    "Blair": "Sample Account Elm",
    "Casey": "Sample Account Fir",
    "Devon": "Sample Account Larch",
    "Emery": "Sample Account Olive",
    "Finley": "Sample Account Pine",
}


def customer_order_cases(rng, count):
    for _ in range(count):
        ids = rng.sample(range(1000, 9999), rng.randint(3, 6))
        customer = rng.choice(tuple(BILLING_ALIASES))
        rows = (
            f"O-{order}|{rng.choice(tuple(BILLING_ALIASES))}|{rng.choice(tuple(INVENTORY_CODES))}"
            for order in ids
        )
        yield {"orders": "; ".join(rows), "customer": customer}


def distinct_cases(rng, count):
    for case in customer_order_cases(rng, count):
        yield {"orders": case["orders"]}


def resolve_distinct(orders):
    return ", ".join(sorted({row.split("|")[2] for row in orders.split("; ")}))


def resolve_customer_count(orders, customer):
    return str(sum(row.split("|")[1] == customer for row in orders.split("; ")))


def inventory_cases(rng, count):
    for _ in range(count):
        yield {"product_name": rng.choice(tuple(INVENTORY_CODES))}


def resolve_inventory(product_name):
    return INVENTORY_CODES[product_name]


def alias_cases(rng, count):
    for _ in range(count):
        yield {"customer_name": rng.choice(tuple(BILLING_ALIASES))}


def resolve_alias(customer_name):
    return BILLING_ALIASES[customer_name]


SCHEMA = Schema(
    id="orders_customer_product_match",
    tools=(
        Tool(
            id="orders_customer_product_match",
            names=(
                "select_order",
                "report_matching_order",
                "report_selected_order",
                "report_order_id",
                "identify_selected_order",
                "return_selected_order",
                "present_selected_order",
                "show_selected_order",
                "report_chosen_order",
                "return_order_selection",
            ),
            descriptions=(
                "Select the supplied order ID.",
                "Report a selected order by ID.",
                "Return the supplied ID as the selected order.",
                "Report the given order as selected.",
                "Identify the selected order using its supplied ID.",
                "Return a selection message for the given order ID.",
                "Report an order selection from the supplied ID.",
                "Show the supplied order ID as the chosen order.",
                "Provide the ID of an already selected order.",
                "Output the given order ID in a selection message.",
            ),
            parameters=(Parameter(names=("order", "order_id")),),
        ),
        Tool(
            id="count_customer_orders",
            names=("count_customer_orders",),
            descriptions=(
                "Count orders belonging to a customer without returning IDs or checking the product.",
            ),
            parameters=(Parameter(("orders",)), Parameter(("customer",))),
        ),
        Tool(
            id="lookup_product_inventory_code",
            names=("lookup_product_inventory_code",),
            descriptions=("Return the inventory code for a product name.",),
            parameters=(Parameter(("product_name",)),),
        ),
        Tool(
            id="read_customer_billing_alias",
            names=("read_customer_billing_alias",),
            descriptions=("Return the recorded billing alias for a customer.",),
            parameters=(Parameter(("customer_name",)),),
        ),
        Tool(
            id="list_distinct_order_products",
            names=("list_distinct_order_products",),
            descriptions=(
                "Return the distinct product names in order rows, omitting customer names and IDs.",
            ),
            parameters=(Parameter(("orders",)),),
        ),
    ),
    tasks=(
        Task(
            id="match",
            traces=(
                (
                    User(
                        (
                            "Select the order for customer {customer} and product {product}. Entries are ID|customer|product: {orders}.",
                            "Which order in {orders} matches both {customer} and {product}? Entries are ID|customer|product; select its ID.",
                            "Find the order ID for {customer} buying {product}; the entries are ID|customer|product: {orders}.",
                            "From these ID|customer|product entries, select the order matching customer {customer} and product {product}: {orders}.",
                            "Identify the order for {customer}'s {product} from {orders}, formatted ID|customer|product.",
                            "Which ID belongs to the {product} order placed by {customer}? Records in ID|customer|product format: {orders}.",
                            "Please select the matching order for customer {customer}, product {product}: {orders} (ID|customer|product).",
                            "In {orders}, each record is ID|customer|product. Return the order ID matching both {customer} and {product}.",
                            "Locate the {product} purchase by {customer} and select its order ID from {orders}; fields are ID|customer|product.",
                            "Choose the ID whose customer is {customer} and product is {product}. The records are ID|customer|product: {orders}.",
                            "For customer {customer}, find the {product} order in this ID|customer|product list and select it: {orders}.",
                            "Select the order matching these two criteria: customer {customer}, product {product}. Entries are ID|customer|product: {orders}.",
                        )
                    ),
                    Call("orders_customer_product_match"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="distinct",
            traces=(
                (
                    User(
                        (
                            "Sample orders (ID|customer|product): {orders}. List each product once in alphabetical order. Leave out IDs and names.",
                            "From {orders}, whose fields are ID|customer|product, return a sorted list of unique product names only.",
                        )
                    ),
                    Call("list_distinct_order_products"),
                    Assistant(
                        ("Products: {result}.", "Distinct product names: {result}.")
                    ),
                ),
            ),
            cases=distinct_cases,
        ),
        Task(
            id="customer_count",
            traces=(
                (
                    User(
                        (
                            "How many of these orders belong to {customer}? Records are ID|customer|product: {orders}. Give a count only.",
                            "In the ID|customer|product records {orders}, count every order by {customer} regardless of product.",
                        )
                    ),
                    Call("count_customer_orders"),
                    Assistant(("{result} orders.",)),
                ),
            ),
            cases=customer_order_cases,
        ),
        Task(
            id="inventory",
            traces=(
                (
                    User(
                        (
                            "Which inventory code is assigned to the sample product {product_name}?",
                            "Look up the catalog stock code for {product_name}, not an order number.",
                        )
                    ),
                    Call("lookup_product_inventory_code"),
                    Assistant(("Inventory code: {result}.",)),
                ),
            ),
            cases=inventory_cases,
        ),
        Task(
            id="alias",
            traces=(
                (
                    User(
                        (
                            "What billing alias does the fictional sample registry list for {customer_name}?",
                            "Read the example billing display name associated with {customer_name}; no billing details are needed.",
                        )
                    ),
                    Call("read_customer_billing_alias"),
                    Assistant(("Billing alias: {result}.",)),
                ),
            ),
            cases=alias_cases,
        ),
    ),
)


SIMULATIONS = {
    "orders_customer_product_match": (prepare, resolve),
    "list_distinct_order_products": (prepare_case, resolve_distinct),
    "count_customer_orders": (prepare_case, resolve_customer_count),
    "lookup_product_inventory_code": (prepare_case, resolve_inventory),
    "read_customer_billing_alias": (prepare_case, resolve_alias),
}
