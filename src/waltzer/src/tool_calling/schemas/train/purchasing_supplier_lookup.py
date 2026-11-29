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

SUPPLIERS = {
    f"P{100 + i}": supplier
    for i, supplier in enumerate(
        (
            "Acorn",
            "Beacon",
            "Cedar",
            "Delta",
            "Elm",
            "Fjord",
            "Grove",
            "Harbor",
            "Ivy",
            "Juniper",
            "Kite",
            "Linden",
        )
    )
}


def cases(rng, count):
    for _ in range(count):
        yield {"product_id": rng.choice(tuple(SUPPLIERS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"product_id": case["product_id"]})


def resolve(product_id):
    return SUPPLIERS[product_id]


PURCHASE_UNITS = {
    "P100": "each",
    "P101": "roll",
    "P102": "pallet",
    "P103": "case",
    "P104": "case",
    "P105": "each",
    "P106": "pack",
    "P107": "roll",
    "P108": "bag",
    "P109": "ream",
    "P110": "pack",
    "P111": "each",
}
LEAD_DAYS = {"P100": 3, "P101": 12, "P102": 15, "P103": 5, "P104": 7, "P105": 4}
SUBSTITUTES = {
    "P100": ("P105", "P111"),
    "P103": ("P104",),
    "P106": ("P110",),
    "P109": (),
}
SUPPLIER_QUOTES = {
    "P100": {"USD": "7.50", "GBP": "5.95"},
    "P101": {"USD": "24.80", "GBP": "19.65"},
    "P104": {"USD": "36.00", "GBP": "28.40"},
    "P106": {"USD": "12.20", "GBP": "9.75"},
}


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_get_product_purchase_unit(rng, count):
    for _ in range(count):
        yield {"product_id": rng.choice(tuple(PURCHASE_UNITS))}


def get_product_purchase_unit(product_id):
    return PURCHASE_UNITS[product_id]


def cases_lookup_supplier_lead_days(rng, count):
    for _ in range(count):
        product_id = rng.choice(tuple(LEAD_DAYS))
        yield {"supplier_id": SUPPLIERS[product_id], "product_id": product_id}


def lookup_supplier_lead_days(supplier_id, product_id):
    if SUPPLIERS.get(product_id) != supplier_id or product_id not in LEAD_DAYS:
        return "not recorded"
    return str(LEAD_DAYS[product_id])


def cases_list_approved_product_substitutes(rng, count):
    for _ in range(count):
        yield {"product_id": rng.choice(tuple(SUBSTITUTES))}


def list_approved_product_substitutes(product_id):
    return ", ".join(SUBSTITUTES[product_id]) or "none"


def cases_read_latest_supplier_quote(rng, count):
    for _ in range(count):
        yield {
            "product_id": rng.choice(tuple(SUPPLIER_QUOTES)),
            "quote_currency": rng.choice(("USD", "GBP")),
        }


def read_latest_supplier_quote(product_id, quote_currency):
    return f"{quote_currency} {SUPPLIER_QUOTES[product_id][quote_currency]}"


SCHEMA = Schema(
    id="purchasing_supplier_lookup",
    tools=(
        Tool(
            id="purchasing_supplier_lookup",
            names=(
                "lookup_product_supplier",
                "find_supplier",
                "get_product_supplier",
                "query_supplier_directory",
                "identify_product_supplier",
                "retrieve_item_supplier",
                "find_supplier_by_product",
                "lookup_item_supplier",
                "read_product_supplier",
                "show_product_supplier",
            ),
            descriptions=(
                "Look up the supplier of a product in the sample directory.",
                "Return the sample directory supplier for a product ID.",
                "Find the recorded supplier for a product identifier.",
                "Query the sample directory for a product's supplier.",
                "Retrieve the supplier associated with an item ID.",
                "Identify who supplies the given product in the sample directory.",
                "Show the supplier recorded for a product.",
                "Read a product's supplier from the sample directory.",
                "Get the supplier assigned to the specified product ID.",
                "Find an item's supplier using its product identifier.",
            ),
            parameters=(Parameter(names=("product_id", "item_id")),),
        ),
        Tool(
            id="lookup_supplier_lead_days",
            names=("lookup_supplier_lead_days",),
            descriptions=("Return a supplier's usual lead time for a product.",),
            parameters=(Parameter(("supplier_id",)), Parameter(("product_id",))),
        ),
        Tool(
            id="get_product_purchase_unit",
            names=("get_product_purchase_unit",),
            descriptions=("Look up the unit in which a product is ordered.",),
            parameters=(Parameter(("product_id",)),),
        ),
        Tool(
            id="list_approved_product_substitutes",
            names=("list_approved_product_substitutes",),
            descriptions=("Return approved substitutes for a purchasing SKU.",),
            parameters=(Parameter(("product_id",)),),
        ),
        Tool(
            id="read_latest_supplier_quote",
            names=("read_latest_supplier_quote",),
            descriptions=("Read the latest unit price for a supplied item.",),
            parameters=(Parameter(("product_id",)), Parameter(("quote_currency",))),
        ),
    ),
    tasks=(
        Task(
            id="supplier",
            traces=(
                (
                    User(
                        (
                            "Who supplies product {product_id}?",
                            "Find the supplier for product ID {product_id}.",
                            "Look up {product_id} in the sample supplier directory.",
                            "Which supplier is recorded for product {product_id}?",
                            "Get the directory supplier assigned to {product_id}.",
                            "Identify the supplier of item {product_id}.",
                            "Query the sample directory for the supplier of {product_id}.",
                            "What supplier is associated with product ID {product_id}?",
                            "Retrieve the recorded supplier for {product_id}.",
                            "Show who supplies item {product_id} in the sample directory.",
                            "Check the supplier directory for product {product_id}.",
                            "Give the supplier listed for {product_id}.",
                        )
                    ),
                    Call("purchasing_supplier_lookup"),
                    Assistant(
                        (
                            "The supplier is {result}.",
                            "{product_id} is supplied by {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_product_purchase_unit",
            traces=(
                (
                    User(
                        (
                            "Should the purchase order for {product_id} use each, case, or another unit?",
                            "What ordering unit does the sample directory specify for product {product_id}?",
                        )
                    ),
                    Call("get_product_purchase_unit"),
                    Assistant(("Use {result} on the purchase order.", "{result}")),
                ),
            ),
            cases=cases_get_product_purchase_unit,
        ),
        Task(
            id="lookup_supplier_lead_days",
            traces=(
                (
                    User(
                        (
                            "How many lead days are quoted for {product_id} from supplier {supplier_id}?",
                            "For an order of product {product_id} through {supplier_id}, look up the recorded lead time in days.",
                        )
                    ),
                    Call("lookup_supplier_lead_days"),
                    Assistant(("The lead time is {result} days.", "{result}")),
                ),
            ),
            cases=cases_lookup_supplier_lead_days,
        ),
        Task(
            id="list_approved_product_substitutes",
            traces=(
                (
                    User(
                        (
                            "What can we order instead of {product_id} from the approved substitutes list?",
                            "If we cannot buy {product_id}, which alternative product IDs are already approved?",
                        )
                    ),
                    Call("list_approved_product_substitutes"),
                    Assistant(("Approved substitutes: {result}.", "{result}")),
                ),
            ),
            cases=cases_list_approved_product_substitutes,
        ),
        Task(
            id="read_latest_supplier_quote",
            traces=(
                (
                    User(
                        (
                            "What is the newest recorded quote in {quote_currency} for one purchase unit of {product_id}?",
                            "Check the current sample supplier quote for product {product_id}, priced in {quote_currency} per purchase unit.",
                        )
                    ),
                    Call("read_latest_supplier_quote"),
                    Assistant(("The quoted unit price is {result}.", "{result}")),
                ),
            ),
            cases=cases_read_latest_supplier_quote,
        ),
    ),
)


SIMULATIONS = {
    "purchasing_supplier_lookup": (prepare, resolve),
    "get_product_purchase_unit": (prepare, get_product_purchase_unit),
    "lookup_supplier_lead_days": (prepare_direct, lookup_supplier_lead_days),
    "list_approved_product_substitutes": (prepare, list_approved_product_substitutes),
    "read_latest_supplier_quote": (prepare_direct, read_latest_supplier_quote),
}
