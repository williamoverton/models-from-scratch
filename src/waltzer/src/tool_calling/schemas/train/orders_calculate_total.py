from decimal import Decimal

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
        cents = rng.randint(1, 50000)
        yield {
            "price": f"{cents // 100}.{cents % 100:02d}",
            "quantity": str(rng.randint(1, 100)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(price, quantity):
    return f"{Decimal(price) * int(quantity):.2f}"


SHIPPING_RATES = {  # (base charge, per-item charge)
    "standard": (Decimal("3.50"), Decimal("0.35")),
    "priority": (Decimal("7.00"), Decimal("0.80")),
    "economy": (Decimal("2.00"), Decimal("0.25")),
}
CURRENCY_STYLES = {"USD": "$", "GBP": "£", "EUR": "€"}


def bulk_cases(rng, count):
    for case in cases(rng, count):
        standard = Decimal(case["price"])
        reduction = rng.randint(1, int(standard * 100)) / Decimal(100)
        yield {
            "standard_price": case["price"],
            "bulk_price": f"{standard - reduction:.2f}",
            "quantity": case["quantity"],
        }


def resolve_bulk(standard_price, bulk_price, quantity):
    return f"{(Decimal(standard_price) - Decimal(bulk_price)) * int(quantity):.2f}"


def tax_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "taxable_amount": case["price"],
            "tax_percent": rng.choice(("4", "5.25", "7.5", "8.875", "10")),
        }


def resolve_tax(taxable_amount, tax_percent):
    return f"{Decimal(taxable_amount) * Decimal(tax_percent) / 100:.2f}"


def shipping_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "quantity": case["quantity"],
            "shipping_tier": rng.choice(tuple(SHIPPING_RATES)),
        }


def resolve_shipping(quantity, shipping_tier):
    base, per_item = SHIPPING_RATES[shipping_tier]
    return f"{base + per_item * int(quantity):.2f}"


def unit_format_cases(rng, count):
    for _ in range(count):
        cents = rng.randint(1, 500000)
        yield {
            "unit_price": f"{cents // 100}.{cents % 100:02d}",
            "currency_code": rng.choice(tuple(CURRENCY_STYLES)),
        }


def resolve_unit_format(unit_price, currency_code):
    return f"{CURRENCY_STYLES[currency_code]}{Decimal(unit_price):,.2f}"


SCHEMA = Schema(
    id="orders_price_quantity_total",
    tools=(
        Tool(
            id="orders_price_quantity_total",
            names=(
                "calculate_total",
                "compute_order_total",
                "multiply_price_quantity",
                "calculate_item_total",
                "compute_price_quantity_total",
                "get_order_price_total",
                "calculate_units_cost",
                "compute_units_price",
                "calculate_untaxed_total",
                "compute_line_item_total",
            ),
            descriptions=(
                "Multiply a unit price in dollars by a quantity, returning dollars.",
                "Compute the dollar total from price and quantity.",
                "Calculate the total cost of the supplied units at their unit price.",
                "Multiply the given dollar price by the number of units.",
                "Return the price times quantity in dollars.",
                "Compute the total before tax or other charges.",
                "Calculate the untaxed cost for a quantity at a dollar unit price.",
                "Determine the dollar amount for the supplied price and count.",
                "Return the product of unit price and quantity as a dollar amount.",
                "Compute an order line total without additional charges.",
            ),
            parameters=(
                Parameter(names=("price", "unit_price")),
                Parameter(names=("quantity", "units")),
            ),
        ),
        Tool(
            id="calculate_sales_tax_amount",
            names=("calculate_sales_tax_amount",),
            descriptions=(
                "Calculate just the tax charged on a taxable dollar amount.",
            ),
            parameters=(Parameter(("taxable_amount",)), Parameter(("tax_percent",))),
        ),
        Tool(
            id="estimate_quantity_shipping_charge",
            names=("estimate_quantity_shipping_charge",),
            descriptions=(
                "Calculate shipping charges for the supplied item count and shipping tier.",
            ),
            parameters=(Parameter(("quantity",)), Parameter(("shipping_tier",))),
        ),
        Tool(
            id="calculate_bulk_order_savings",
            names=("calculate_bulk_order_savings",),
            descriptions=(
                "Return the difference between standard and bulk unit prices across the requested quantity.",
            ),
            parameters=(
                Parameter(("standard_price",)),
                Parameter(("bulk_price",)),
                Parameter(("quantity",)),
            ),
        ),
        Tool(
            id="format_order_unit_price",
            names=("format_order_unit_price",),
            descriptions=(
                "Format the single-unit price in the requested currency display style.",
            ),
            parameters=(Parameter(("unit_price",)), Parameter(("currency_code",))),
        ),
    ),
    tasks=(
        Task(
            id="total",
            traces=(
                (
                    User(
                        (
                            "Calculate the total for {quantity} units at ${price} each, with no tax or other charges.",
                            "What is the price of {quantity} items at ${price} per item? Exclude taxes and other charges.",
                            "Find the untaxed total for {quantity} units priced at ${price} each, with no other charges.",
                            "Multiply ${price} per unit by {quantity} units to get the total before tax or other charges.",
                            "How much do {quantity} items cost at ${price} each, excluding tax and additional charges?",
                            "Compute the line total for {quantity} units at a unit price of ${price}; add no taxes or fees.",
                            "At ${price} apiece, what is the total for {quantity} items without tax or other charges?",
                            "Calculate the price times quantity: ${price} per unit and {quantity} units, excluding all other charges.",
                            "Give the total cost of {quantity} units at ${price} each before taxes and other charges.",
                            "What is the untaxed amount for {quantity} items costing ${price} per item, without additional charges?",
                            "Please calculate the order line total for {quantity} units at ${price} each, with no tax or extras.",
                            "For {quantity} items at a unit price of ${price}, calculate the total excluding tax and other charges.",
                        )
                    ),
                    Call("orders_price_quantity_total"),
                    Assistant(
                        ("The total is ${result}.", "The order total is ${result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="bulk",
            traces=(
                (
                    User(
                        (
                            "For {quantity} units, the standard price is ${standard_price} each and the bulk price is ${bulk_price}. How much would the bulk quote save before tax?",
                            "How many dollars would I save on {quantity} items at the bulk unit price of ${bulk_price} instead of ${standard_price}? Exclude taxes and fees.",
                        )
                    ),
                    Call("calculate_bulk_order_savings"),
                    Assistant(
                        ("Bulk savings: ${result}.", "You would save ${result}.")
                    ),
                ),
            ),
            cases=bulk_cases,
        ),
        Task(
            id="tax",
            traces=(
                (
                    User(
                        (
                            "How much tax is charged on ${taxable_amount} at {tax_percent}%? Give the tax alone to the nearest cent.",
                            "Apply a {tax_percent}% sales tax rate to ${taxable_amount}. Give only the tax, not the total with tax.",
                        )
                    ),
                    Call("calculate_sales_tax_amount"),
                    Assistant(("The tax is ${result}.",)),
                ),
            ),
            cases=tax_cases,
        ),
        Task(
            id="shipping",
            traces=(
                (
                    User(
                        (
                            "What does sample {shipping_tier} shipping cost for {quantity} items? Do not include the item price.",
                            "For a shipment of {quantity} units at the sample {shipping_tier} tier, estimate the shipping charge alone.",
                        )
                    ),
                    Call("estimate_quantity_shipping_charge"),
                    Assistant(("Estimated shipping: ${result}.",)),
                ),
            ),
            cases=shipping_cases,
        ),
        Task(
            id="unit_format",
            traces=(
                (
                    User(
                        (
                            "Display the single-unit amount {unit_price} in {currency_code} using the currency symbol, comma grouping, and two decimals. Do not convert it.",
                            "For a price label, format {unit_price} {currency_code} with its currency symbol and two decimal places, without changing the amount.",
                        )
                    ),
                    Call("format_order_unit_price"),
                    Assistant(("Formatted price: {result}.",)),
                ),
            ),
            cases=unit_format_cases,
        ),
    ),
)


SIMULATIONS = {
    "orders_price_quantity_total": (prepare, resolve),
    "calculate_bulk_order_savings": (prepare, resolve_bulk),
    "calculate_sales_tax_amount": (prepare, resolve_tax),
    "estimate_quantity_shipping_charge": (prepare, resolve_shipping),
    "format_order_unit_price": (prepare, resolve_unit_format),
}
