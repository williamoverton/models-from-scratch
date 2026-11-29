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
        ids = rng.sample(range(100, 999), 5)
        counts = rng.sample(range(1, 150), 5)
        yield {
            "products": "; ".join(f"P{p}: {n}" for p, n in zip(ids, counts)),
            "winner": f"P{ids[counts.index(max(counts))]}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"product_id": case["winner"]})


def resolve(product_id):
    return f"Flagged product {product_id}."


WEEKLY_REVENUE = {
    "P104": {"2027-W03": "780.25", "2027-W04": "942.50"},
    "P207": {"2027-W03": "632.00", "2027-W04": "614.75"},
    "P512": {"2027-W03": "210.00", "2027-W04": "450.00"},
    "P718": {"2027-W03": "885.00", "2027-W04": "825.00"},
}
UNITS_RETURNED = {
    "P104": {"2027-01": 3, "2027-02": 6},
    "P207": {"2027-01": 0, "2027-02": 2},
    "P512": {"2027-01": 9, "2027-02": 7},
    "P718": {"2027-01": 4, "2027-02": 1},
}
REVIEW_COUNTS = {
    "north": {"P104": 12, "P207": 6, "P512": 9, "P718": 25},
    "south": {"P104": 8, "P207": 18, "P512": 11, "P718": 7},
}


def prepare_direct(*, task_id, case):
    return Decision(fields=case, arguments=case)


def cases_compute_sell_through_rate(rng, count):
    for _ in range(count):
        product, other = rng.sample(tuple(WEEKLY_REVENUE), 2)
        received = rng.randint(10, 190)
        sold = rng.randint(0, received)
        sales = [(product, sold), (other, rng.randint(1, 190))]
        rng.shuffle(sales)
        yield {
            "received_product": product,
            "units_sold": str(sold),
            "units_received": str(received),
            "sales": "; ".join(f"{sku}: {quantity}" for sku, quantity in sales),
        }


def prepare_compute_sell_through_rate(*, task_id, case):
    return Decision(
        fields=case,
        arguments={
            "units_sold": case["units_sold"],
            "units_received": case["units_received"],
        },
    )


def compute_sell_through_rate(units_sold, units_received):
    return (
        f"{100 * int(units_sold) / int(units_received):.2f}".rstrip("0").rstrip(".")
        + "%"
    )


def cases_get_product_weekly_revenue(rng, count):
    for _ in range(count):
        yield {
            "product_id": rng.choice(tuple(WEEKLY_REVENUE)),
            "week": rng.choice(("2027-W03", "2027-W04")),
        }


def get_product_weekly_revenue(product_id, week):
    return f"${WEEKLY_REVENUE[product_id][week]}"


def cases_get_product_units_returned(rng, count):
    for _ in range(count):
        yield {
            "product_id": rng.choice(tuple(UNITS_RETURNED)),
            "sales_period": rng.choice(("2027-01", "2027-02")),
        }


def get_product_units_returned(product_id, sales_period):
    return str(UNITS_RETURNED[product_id][sales_period])


def cases_rank_products_by_review_count(rng, count):
    for _ in range(count):
        yield {
            "product_ids": "; ".join(rng.sample(tuple(WEEKLY_REVENUE), 3)),
            "store_id": rng.choice(tuple(REVIEW_COUNTS)),
        }


def rank_products_by_review_count(product_ids, store_id):
    counts = REVIEW_COUNTS[store_id]
    return ", ".join(
        sorted(product_ids.split("; "), key=counts.__getitem__, reverse=True)
    )


SCHEMA = Schema(
    id="retail_best_seller",
    tools=(
        Tool(
            id="retail_best_seller",
            names=(
                "flag_product",
                "mark_product",
                "flag_product_id",
                "mark_product_for_review",
                "report_flagged_product",
                "select_product_for_review",
                "record_product_flag",
                "submit_product_flag",
                "identify_flagged_product",
                "register_product_selection",
            ),
            descriptions=(
                "Flag the product with the supplied ID.",
                "Mark the specified product for review.",
                "Record a flag for the given product ID.",
                "Report the product selected for flagging.",
                "Select the specified product for review.",
                "Submit a product ID to be flagged.",
                "Identify the product to mark by ID.",
                "Register the given product as flagged.",
                "Mark a product using its identifier.",
                "Capture the ID of the selected product.",
            ),
            parameters=(Parameter(names=("product_id", "item_id")),),
        ),
        Tool(
            id="get_product_weekly_revenue",
            names=("get_product_weekly_revenue",),
            descriptions=("Return sales revenue for a product in a given week.",),
            parameters=(Parameter(("product_id",)), Parameter(("week",))),
        ),
        Tool(
            id="get_product_units_returned",
            names=("get_product_units_returned",),
            descriptions=("Return the number of units returned for a product.",),
            parameters=(Parameter(("product_id",)), Parameter(("sales_period",))),
        ),
        Tool(
            id="compute_sell_through_rate",
            names=("compute_sell_through_rate",),
            descriptions=("Express units sold as a percentage of units received.",),
            parameters=(Parameter(("units_sold",)), Parameter(("units_received",))),
        ),
        Tool(
            id="rank_products_by_review_count",
            names=("rank_products_by_review_count",),
            descriptions=("Order product IDs by number of customer reviews.",),
            parameters=(Parameter(("product_ids",)), Parameter(("store_id",))),
        ),
    ),
    tasks=(
        Task(
            id="best",
            traces=(
                (
                    User(
                        (
                            "Sales counts by product ID: {products}. Flag the product with the highest count.",
                            "Which product sold the most? Flag it from these ID: count pairs: {products}.",
                            "Flag the top-selling product in these ID and sales-count pairs: {products}.",
                            "Select and flag the product with the greatest sales count: {products}.",
                            "From {products}, mark the product ID with the most units sold.",
                            "Identify and flag the highest-selling product using {products}.",
                            "Sales by ID are {products}; flag the one with maximum sales.",
                            "Which ID has the largest sales count in {products}? Flag it.",
                            "Review these product sales: {products}. Flag the best seller.",
                            "Mark the product that sold the greatest number from {products}.",
                            "Given {products} as product IDs and counts, flag the sales leader.",
                            "Find the highest count in {products} and flag its product.",
                        )
                    ),
                    Call("retail_best_seller"),
                    Assistant(("{result}", "Selection: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="compute_sell_through_rate",
            traces=(
                (
                    User(
                        (
                            "Receipt and sales notes: {received_product} received {units_received} units; sales were {sales}. What percentage of received units sold for {received_product}?",
                            "From {sales}, use only sales for {received_product}. What percentage of its {units_received} received units sold?",
                        )
                    ),
                    Call("compute_sell_through_rate"),
                    Assistant(("Sell-through was {result}.", "{result}")),
                ),
            ),
            cases=cases_compute_sell_through_rate,
        ),
        Task(
            id="get_product_weekly_revenue",
            traces=(
                (
                    User(
                        (
                            "How much sales revenue did {product_id} bring in during {week}?",
                            "Look up the dollar revenue in the sample ledger for {product_id} in week {week}.",
                        )
                    ),
                    Call("get_product_weekly_revenue"),
                    Assistant(("The ledger shows {result}.", "{result}")),
                ),
            ),
            cases=cases_get_product_weekly_revenue,
        ),
        Task(
            id="get_product_units_returned",
            traces=(
                (
                    User(
                        (
                            "How many units of {product_id} came back as returns for sales period {sales_period}?",
                            "Find the number of returned units of {product_id} recorded in period {sales_period}.",
                        )
                    ),
                    Call("get_product_units_returned"),
                    Assistant(("Units returned: {result}.", "{result}")),
                ),
            ),
            cases=cases_get_product_units_returned,
        ),
        Task(
            id="rank_products_by_review_count",
            traces=(
                (
                    User(
                        (
                            "Rank {product_ids} at the {store_id} store from most to fewest customer reviews.",
                            "Using review counts at {store_id}, put these products in descending order: {product_ids}.",
                        )
                    ),
                    Call("rank_products_by_review_count"),
                    Assistant(("Most to fewest: {result}.", "{result}")),
                ),
            ),
            cases=cases_rank_products_by_review_count,
        ),
    ),
)


SIMULATIONS = {
    "retail_best_seller": (prepare, resolve),
    "compute_sell_through_rate": (
        prepare_compute_sell_through_rate,
        compute_sell_through_rate,
    ),
    "get_product_weekly_revenue": (prepare_direct, get_product_weekly_revenue),
    "get_product_units_returned": (prepare_direct, get_product_units_returned),
    "rank_products_by_review_count": (prepare_direct, rank_products_by_review_count),
}
