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


CATEGORIES = {
    "Railway Co": "travel",
    "City Taxi": "travel",
    "Paper Mart": "office supplies",
    "Ink Depot": "office supplies",
    "Cafe Central": "meals",
    "Garden Bistro": "meals",
}


def cases(rng, count):
    for _ in range(count):
        yield {"merchant": rng.choice(tuple(CATEGORIES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(merchant):
    return f"{merchant}: {CATEGORIES[merchant]}"


BILLING_COUNTRIES = {
    "Railway Co": "Canada",
    "City Taxi": "Ireland",
    "Paper Mart": "United Kingdom",
    "Ink Depot": "Australia",
    "Cafe Central": "France",
    "Garden Bistro": "Belgium",
}
NETWORK_CATEGORIES = {
    "MER-01": "4112",
    "MER-02": "4121",
    "MER-03": "5943",
    "MER-04": "5812",
}


def cases_normalize_receipt_merchant(rng, count):
    for case in cases(rng, count):
        raw = rng.choice((str.lower, str.upper, str.swapcase))(case["merchant"])
        yield {"merchant": f"  {'  '.join(raw.split())}  "}


def resolve_normalize_receipt_merchant(merchant):
    key = " ".join(merchant.split()).casefold()
    return next(
        (name for name in CATEGORIES if name.casefold() == key),
        " ".join(merchant.split()),
    )


def resolve_get_merchant_billing_country(merchant):
    return BILLING_COUNTRIES[merchant]


def cases_read_card_network_category(rng, count):
    for _ in range(count):
        yield {"merchant_id": rng.choice(tuple(NETWORK_CATEGORIES))}


def resolve_read_card_network_category(merchant_id):
    return NETWORK_CATEGORIES[merchant_id]


COST_CENTERS = {
    "OPS-10": "Operations",
    "LAB-20": "Laboratory",
    "FIN-30": "Finance",
    "IT-40": "Technology",
}
RECEIPT_MERCHANTS = {
    "RCPT-101": "Ink Depot",
    "RCPT-203": "City Taxi",
    "RCPT-507": "Garden Bistro",
}


def cases_record_receipt_cost_center(rng, count):
    for _ in range(count):
        yield {
            "receipt_id": rng.choice(tuple(RECEIPT_MERCHANTS)),
            "cost_center": rng.choice(tuple(COST_CENTERS)),
        }


def resolve_record_receipt_cost_center(receipt_id, cost_center):
    return f"Receipt {receipt_id} ({RECEIPT_MERCHANTS[receipt_id]}) assigned to {COST_CENTERS[cost_center]} ({cost_center})."


SCHEMA = Schema(
    id="finance_categorize_merchant",
    tools=(
        Tool(
            id="finance_categorize_merchant",
            names=(
                "categorize_merchant",
                "lookup_expense_category",
                "classify_merchant_expense",
                "get_merchant_category",
                "find_merchant_expense_category",
                "apply_merchant_category_rules",
                "resolve_merchant_category",
                "identify_merchant_category",
                "lookup_merchant_classification",
                "classify_expense_merchant",
            ),
            descriptions=(
                "Determine the sample expense category for a merchant.",
                "Look up a merchant's category in the sample rules.",
                "Classify a merchant using the provided sample expense mapping.",
                "Find the mapped expense category for the named merchant.",
                "Apply the sample merchant-to-category rules.",
                "Identify the category assigned to a merchant by the sample rules.",
                "Resolve a merchant's expense category from the fixed mapping.",
                "Return the merchant and its mapped expense category.",
                "Look up the sample classification for a specified merchant.",
                "Use the fixed merchant rules to categorize an expense.",
            ),
            parameters=(Parameter(names=("merchant", "merchant_name")),),
        ),
        Tool(
            id="normalize_receipt_merchant",
            names=("normalize_receipt_merchant",),
            descriptions=(
                "Clean up merchant spelling without categorizing the receipt.",
            ),
            parameters=(Parameter(("merchant",)),),
        ),
        Tool(
            id="read_card_network_category",
            names=("read_card_network_category",),
            descriptions=("Look up a merchant's card-network category code.",),
            parameters=(Parameter(("merchant_id",)),),
        ),
        Tool(
            id="get_merchant_billing_country",
            names=("get_merchant_billing_country",),
            descriptions=("Read the country listed in a merchant's billing profile.",),
            parameters=(Parameter(("merchant",)),),
        ),
        Tool(
            id="record_receipt_cost_center",
            names=("record_receipt_cost_center",),
            descriptions=("Attach a department code to an expense receipt.",),
            parameters=(
                Parameter(("receipt_id",)),
                Parameter(("cost_center",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="categorize",
            traces=(
                (
                    User(
                        (
                            "Use these merchant rules: Railway Co and City Taxi are travel; Paper Mart and Ink Depot are office supplies; Cafe Central and Garden Bistro are meals. Categorize the expense from {merchant}.",
                            "Categorize {merchant} using this mapping: travel = Railway Co or City Taxi; office supplies = Paper Mart or Ink Depot; meals = Cafe Central or Garden Bistro.",
                            "What category applies to {merchant}? Railway Co and City Taxi map to travel, Paper Mart and Ink Depot to office supplies, and Cafe Central and Garden Bistro to meals.",
                            "Classify the expense for {merchant}: travel includes Railway Co and City Taxi; office supplies includes Paper Mart and Ink Depot; meals includes Cafe Central and Garden Bistro.",
                            "Using the rules Railway Co/City Taxi = travel, Paper Mart/Ink Depot = office supplies, Cafe Central/Garden Bistro = meals, find the category for {merchant}.",
                            "For {merchant}, select its expense category from this mapping: Railway Co and City Taxi are travel; Paper Mart and Ink Depot are office supplies; Cafe Central and Garden Bistro are meals.",
                            "Assign {merchant} a category under these rules: travel for Railway Co or City Taxi, office supplies for Paper Mart or Ink Depot, meals for Cafe Central or Garden Bistro.",
                            "Which expense category is {merchant} in? Travel: Railway Co, City Taxi. Office supplies: Paper Mart, Ink Depot. Meals: Cafe Central, Garden Bistro.",
                            "Look up {merchant} using the sample categories: Railway Co and City Taxi are travel, Paper Mart and Ink Depot office supplies, Cafe Central and Garden Bistro meals.",
                            "Apply this merchant mapping to {merchant}: Railway Co and City Taxi go to travel; Paper Mart and Ink Depot to office supplies; Cafe Central and Garden Bistro to meals.",
                            "Categorize the merchant {merchant}. Travel merchants are Railway Co and City Taxi; office supplies merchants are Paper Mart and Ink Depot; meal merchants are Cafe Central and Garden Bistro.",
                            "Find the mapped category for {merchant} given travel = Railway Co and City Taxi, office supplies = Paper Mart and Ink Depot, and meals = Cafe Central and Garden Bistro.",
                            "An expense is from {merchant}. Under the rules Railway Co and City Taxi are travel, Paper Mart and Ink Depot are office supplies, and Cafe Central and Garden Bistro are meals, what is its category?",
                        )
                    ),
                    Call("finance_categorize_merchant"),
                    Assistant(("Category: {result}.", "The rule gives {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="normalize_receipt_merchant",
            traces=(
                (
                    User(
                        (
                            "The receipt imported `{merchant}`. Clean up spacing and capitalization to match the catalog; leave the category alone.",
                            "Rewrite the raw merchant name `{merchant}` in its standard catalog form. Do not categorize the receipt.",
                        )
                    ),
                    Call("normalize_receipt_merchant"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_normalize_receipt_merchant,
        ),
        Task(
            id="get_merchant_billing_country",
            traces=(
                (
                    User(
                        (
                            "Which country appears on the sample billing profile for {merchant}?",
                            "Read the recorded billing country for {merchant}. I don’t need the expense category.",
                        )
                    ),
                    Call("get_merchant_billing_country"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_card_network_category",
            traces=(
                (
                    User(
                        (
                            "What card-network category code is on file for sample merchant {merchant_id}?",
                            "Give me the stored network classification number for merchant ID {merchant_id}, not an expense category.",
                        )
                    ),
                    Call("read_card_network_category"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_card_network_category,
        ),
        Task(
            id="record_receipt_cost_center",
            traces=(
                (
                    User(
                        (
                            "Assign sample receipt {receipt_id} to department code {cost_center}.",
                            "File expense receipt {receipt_id} under cost center {cost_center} in the sample ledger.",
                        )
                    ),
                    Call("record_receipt_cost_center"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_record_receipt_cost_center,
        ),
    ),
)


SIMULATIONS = {
    "finance_categorize_merchant": (prepare, resolve),
    "normalize_receipt_merchant": (direct_case, resolve_normalize_receipt_merchant),
    "get_merchant_billing_country": (direct_case, resolve_get_merchant_billing_country),
    "read_card_network_category": (direct_case, resolve_read_card_network_category),
    "record_receipt_cost_center": (direct_case, resolve_record_receipt_cost_center),
}
