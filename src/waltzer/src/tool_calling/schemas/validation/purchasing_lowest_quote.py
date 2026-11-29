from datetime import date, timedelta
from decimal import Decimal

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
        ids = rng.sample(range(100, 999), 4)
        prices = rng.sample(range(10, 200), 4)
        yield {
            "quotes": "; ".join(f"S{n}: ${p} per unit" for n, p in zip(ids, prices)),
            "winner": f"S{ids[prices.index(min(prices))]}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"supplier_id": case["winner"]})


def resolve(supplier_id):
    return f"Lowest-price supplier selected: {supplier_id}."


def median_quote_cases(rng, count):
    for i in range(count):
        ids = rng.sample(range(1000, 9999), 4)
        center = rng.randint(45, 120)
        low_middle = center - rng.randint(0, 12)
        high_middle = low_middle + 2 * rng.randint(0, 12) + i % 2
        prices = [
            low_middle - rng.randint(1, 20),
            low_middle,
            high_middle,
            high_middle + rng.randint(1, 20),
        ]
        rng.shuffle(prices)
        yield {
            "quotes": "; ".join(
                f"SV{supplier}: ${price} per unit"
                for supplier, price in zip(ids, prices)
            )
        }


def median_quote(quotes):
    prices = sorted(
        Decimal(entry.split("$", 1)[1].removesuffix(" per unit"))
        for entry in quotes.split("; ")
    )
    middle = len(prices) // 2
    amount = (
        prices[middle] if len(prices) % 2 else (prices[middle - 1] + prices[middle]) / 2
    )
    return f"${amount:.2f}"


QUOTE_EXPIRIES = {
    "QV-135": "2028-04-18",
    "QV-281": "2028-05-31",
    "QV-398": "2028-07-02",
    "QV-442": "2028-09-12",
    "QV-517": "2028-12-15",
}


def quote_expiry_cases(rng, count):
    for i in range(count):
        quote_id = rng.choice(tuple(QUOTE_EXPIRIES))
        last_valid = date.fromisoformat(QUOTE_EXPIRIES[quote_id])
        offset = (0, -1, 1)[i % 3] * rng.randint(1, 12)
        yield {
            "quote_id": quote_id,
            "order_date": (last_valid + timedelta(days=offset)).isoformat(),
        }


def quote_validity(quote_id, order_date):
    last_valid = QUOTE_EXPIRIES[quote_id]
    if date.fromisoformat(order_date) <= date.fromisoformat(last_valid):
        return f"valid through {last_valid}"
    return f"expired (last valid date: {last_valid})"


def landed_cost_cases(rng, count):
    for _ in range(count):
        yield {
            "unit_price": f"{rng.randint(3, 74)}.{rng.randrange(100):02d}",
            "quantity": str(rng.randint(1, 200)),
            "freight_charge": f"{rng.randint(0, 60)}.{rng.choice((0, 25, 50, 75)):02d}",
        }


def landed_cost(unit_price, quantity, freight_charge):
    return f"${Decimal(unit_price) * int(quantity) + Decimal(freight_charge):.2f}"


SCHEMA = Schema(
    id="purchasing_lowest_quote",
    tools=(
        Tool(
            id="purchasing_lowest_quote",
            names=(
                "report_lowest_supplier",
                "acknowledge_flagged_supplier",
                "report_selected_supplier",
                "acknowledge_supplier_selection",
                "return_selected_supplier_id",
                "report_lowest_quote_selection",
                "confirm_supplier_selection",
                "echo_supplier_id",
                "show_selected_supplier",
                "report_supplier_choice",
            ),
            descriptions=(
                "Report the supplier selected for the lowest quote.",
                "Identify a selected supplier by ID.",
                "Return the supplied supplier ID as the lowest-price selection.",
                "Acknowledge the provided supplier as the selected lowest-price supplier.",
                "Report the given supplier ID with a lowest-price selection label.",
                "Confirm the selected supplier ID in a lowest-price message.",
                "Echo the supplied supplier identifier as the lowest-price selection.",
                "Present the given supplier as the selected lowest-price supplier.",
                "Output a lowest-price supplier selection for the supplied ID.",
                "Return a selection message for the provided supplier ID.",
            ),
            parameters=(Parameter(names=("supplier_id", "vendor_id")),),
        ),
        Tool(
            id="calculate_median_unit_quote",
            names=("calculate_median_unit_quote",),
            descriptions=(
                "Return the median quoted unit price without identifying any supplier.",
            ),
            parameters=(Parameter(("quotes",)),),
        ),
        Tool(
            id="flag_highest_unit_bid",
            names=("flag_highest_unit_bid",),
            descriptions=("Flag the supplier with the highest quoted unit price.",),
            parameters=(Parameter(("quotes",)),),
        ),
        Tool(
            id="check_supplier_quote_expiry",
            names=("check_supplier_quote_expiry",),
            descriptions=(
                "Check whether a supplier quote is valid on the proposed order date.",
            ),
            parameters=(Parameter(("quote_id",)), Parameter(("order_date",))),
        ),
        Tool(
            id="estimate_quote_landed_cost",
            names=("estimate_quote_landed_cost",),
            descriptions=(
                "Estimate the delivered cost of one quote, including order quantity and freight.",
            ),
            parameters=(
                Parameter(("unit_price",)),
                Parameter(("quantity",)),
                Parameter(("freight_charge",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="lowest",
            traces=(
                (
                    User(
                        (
                            "Choose the supplier with the lowest unit price from these quotes: {quotes}.",
                            "Flag the cheapest supplier by unit price: {quotes}.",
                            "Select the supplier offering the lowest per-unit price in {quotes}.",
                            "From {quotes}, flag the supplier with the cheapest unit price.",
                            "Compare unit prices in {quotes} and choose the lowest-price supplier.",
                            "Which supplier has the minimum price per unit? Choose from {quotes}.",
                            "Find and flag the supplier with the lowest unit quote: {quotes}.",
                            "Using {quotes}, select the supplier whose unit price is smallest.",
                            "The supplier quotes are {quotes}; choose the least expensive per unit.",
                            "Identify the cheapest supplier by unit price from {quotes} and select it.",
                            "For these quotes {quotes}, flag the supplier with the minimum unit price.",
                            "Choose the supplier offering the best unit price among {quotes}.",
                        )
                    ),
                    Call("purchasing_lowest_quote"),
                    Assistant(("{result}", "Selection: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="median_quote",
            traces=(
                (
                    User(
                        (
                            "What is the median per-unit price of these four quotes: {quotes}? Average the two middle prices; do not select a supplier.",
                            "Sort the prices in {quotes} and give the midpoint of the two central unit prices, as dollars and cents. I do not need a supplier recommendation.",
                        )
                    ),
                    Call("calculate_median_unit_quote"),
                    Assistant(
                        (
                            "Median unit price: {result}.",
                            "The median price per unit is {result}.",
                        )
                    ),
                ),
            ),
            cases=median_quote_cases,
        ),
        Task(
            id="quote_validity",
            traces=(
                (
                    User(
                        (
                            "Is sample supplier quote {quote_id} still valid on the proposed order date {order_date}? The expiry date itself is valid.",
                            "Check the sample quote register: can quote {quote_id} be used on {order_date}, counting its last valid day?",
                        )
                    ),
                    Call("check_supplier_quote_expiry"),
                    Assistant(
                        (
                            "Quote status on {order_date}: {result}.",
                            "The quote is {result}.",
                        )
                    ),
                ),
            ),
            cases=quote_expiry_cases,
        ),
        Task(
            id="landed_cost",
            traces=(
                (
                    User(
                        (
                            "The quote is for {quantity} units at ${unit_price} each with a single ${freight_charge} delivery charge. What is the delivered total before tax?",
                            "Calculate the landed cost of {quantity} units at ${unit_price} apiece. Add ${freight_charge} freight once; ignore taxes.",
                        )
                    ),
                    Call("estimate_quote_landed_cost"),
                    Assistant(
                        (
                            "Delivered total: {result}.",
                            "The order would cost {result} including freight.",
                        )
                    ),
                ),
            ),
            cases=landed_cost_cases,
        ),
    ),
)


SIMULATIONS = {
    "purchasing_lowest_quote": (prepare, resolve),
    "calculate_median_unit_quote": (direct_case, median_quote),
    "check_supplier_quote_expiry": (direct_case, quote_validity),
    "estimate_quote_landed_cost": (direct_case, landed_cost),
}
