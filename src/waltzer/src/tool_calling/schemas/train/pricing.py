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
        yield {
            "price": str(rng.randrange(1, 1001)),
            "discount": str(rng.randrange(1, 100)),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def format_cents(cents):
    return f"${cents // 100}.{cents % 100:02d}"


def cases_calculate_savings_amount(rng, count):
    for _ in range(count):
        yield {
            "price": str(rng.randint(10, 900)),
            "discount_percent": str(rng.randint(1, 85)),
        }


def calculate_savings_amount(price, discount_percent):
    return format_cents(int(price) * int(discount_percent))


def cases_estimate_sale_tax_amount(rng, count):
    for _ in range(count):
        yield {"price": str(rng.randint(5, 700)), "tax_rate": str(rng.randint(1, 15))}


def estimate_sale_tax_amount(price, tax_rate):
    return format_cents(int(price) * int(tax_rate))


def cases_apply_fixed_price_rebate(rng, count):
    for _ in range(count):
        price = rng.randint(20, 450)
        rebate = rng.randint(1, price)
        yield {"price": str(price), "rebate_dollars": str(rebate)}


def apply_fixed_price_rebate(price, rebate_dollars):
    return format_cents((int(price) - int(rebate_dollars)) * 100)


def cases_calculate_margin_percent(rng, count):
    for _ in range(count):
        cost = rng.randint(3, 150)
        yield {"unit_cost": str(cost), "selling_price": str(cost + rng.randint(1, 150))}


def calculate_margin_percent(unit_cost, selling_price):
    return f"{100 * (int(selling_price) - int(unit_cost)) / int(selling_price):.2f}%"


SCHEMA = Schema(
    id="sale_price",
    tools=(
        Tool(
            id="sale_price",
            names=(
                "sale_price",
                "apply_discount",
                "calculate_sale_price",
                "compute_discounted_price",
                "calculate_price_after_discount",
                "find_sale_price",
                "determine_discounted_price",
                "apply_percentage_discount",
                "compute_sale_amount",
                "price_after_percent_off",
            ),
            descriptions=(
                "Calculate a sale price in dollars after a percentage discount.",
                "Apply a percentage discount to a dollar price.",
                "Compute the dollar price after the specified percent off.",
                "Find the sale price after applying a percentage discount.",
                "Determine the discounted dollar amount from the original price.",
                "Calculate the final price after reducing the original by a percentage.",
                "Apply the given percent off and return the sale price in dollars.",
                "Compute the price remaining after a percentage reduction.",
                "Find the discounted price from the original dollar price and percent off.",
                "Return the dollar sale price after the specified discount.",
            ),
            parameters=(
                Parameter(names=("price", "original_price")),
                Parameter(names=("discount", "percent_off")),
            ),
        ),
        Tool(
            id="calculate_savings_amount",
            names=("calculate_savings_amount",),
            descriptions=("Return the dollars saved, not the remaining price.",),
            parameters=(Parameter(("price",)), Parameter(("discount_percent",))),
        ),
        Tool(
            id="estimate_sale_tax_amount",
            names=("estimate_sale_tax_amount",),
            descriptions=("Compute tax owed on a listed price.",),
            parameters=(Parameter(("price",)), Parameter(("tax_rate",))),
        ),
        Tool(
            id="apply_fixed_price_rebate",
            names=("apply_fixed_price_rebate",),
            descriptions=("Subtract a flat dollar rebate from a price.",),
            parameters=(Parameter(("price",)), Parameter(("rebate_dollars",))),
        ),
        Tool(
            id="calculate_margin_percent",
            names=("calculate_margin_percent",),
            descriptions=("Return the margin percentage for cost and selling price.",),
            parameters=(Parameter(("unit_cost",)), Parameter(("selling_price",))),
        ),
    ),
    tasks=(
        Task(
            id="sale",
            traces=(
                (
                    User(
                        (
                            "What is the price after {discount}% off ${price}?",
                            "Apply a {discount}% discount to ${price}.",
                            "Find the sale price of ${price} with {discount}% off.",
                            "A ${price} item is discounted by {discount}%; what does it cost?",
                            "Calculate the discounted dollar price: ${price}, less {discount}%.",
                            "How much remains of ${price} after a {discount}% reduction?",
                            "Take {discount}% off the original ${price} price and give the sale price.",
                            "What is the final dollar price for ${price} discounted {discount}%?",
                            "A product costs ${price} before a {discount}% sale. Find its sale price.",
                            "Compute the price after reducing ${price} by {discount}%.",
                            "For a ${price} purchase, determine the price after {discount}% off.",
                            "Give the discounted price in dollars for ${price} at {discount}% off.",
                        )
                    ),
                    Call("sale_price"),
                    Assistant(
                        (
                            "The sale price is {result}.",
                            "After the discount it costs {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_savings_amount",
            traces=(
                (
                    User(
                        (
                            "An item marked ${price} is {discount_percent}% off. How many dollars do I save?",
                            "On a ${price} list price, what is the dollar value of a {discount_percent}% discount?",
                        )
                    ),
                    Call("calculate_savings_amount"),
                    Assistant(("You save {result}.", "{result}")),
                ),
            ),
            cases=cases_calculate_savings_amount,
        ),
        Task(
            id="estimate_sale_tax_amount",
            traces=(
                (
                    User(
                        (
                            "How much tax should go on a ${price} item at a {tax_rate}% tax rate?",
                            "Find just the sales tax, not the total: ${price} before tax, {tax_rate}% rate.",
                        )
                    ),
                    Call("estimate_sale_tax_amount"),
                    Assistant(("The tax is {result}.", "{result}")),
                ),
            ),
            cases=cases_estimate_sale_tax_amount,
        ),
        Task(
            id="apply_fixed_price_rebate",
            traces=(
                (
                    User(
                        (
                            "A ${price} item qualifies for a flat ${rebate_dollars} rebate. What is the price after the rebate?",
                            "What will a ${price} purchase cost once a ${rebate_dollars} cash rebate is subtracted?",
                        )
                    ),
                    Call("apply_fixed_price_rebate"),
                    Assistant(("After the rebate: {result}.", "{result}")),
                ),
            ),
            cases=cases_apply_fixed_price_rebate,
        ),
        Task(
            id="calculate_margin_percent",
            traces=(
                (
                    User(
                        (
                            "An item costs ${unit_cost} and sells for ${selling_price}. What is the gross margin as a percentage of the selling price?",
                            "We charge ${selling_price} for a unit that costs us ${unit_cost}. What percentage of revenue is gross margin, to two decimals?",
                        )
                    ),
                    Call("calculate_margin_percent"),
                    Assistant(("Gross margin is {result}.", "{result}")),
                ),
            ),
            cases=cases_calculate_margin_percent,
        ),
    ),
)


def resolve(price, discount):
    cents = int(price) * (100 - int(discount))
    return f"${cents // 100}.{cents % 100:02d}"


SIMULATIONS = {
    "sale_price": (prepare, resolve),
    "calculate_savings_amount": (prepare, calculate_savings_amount),
    "estimate_sale_tax_amount": (prepare, estimate_sale_tax_amount),
    "apply_fixed_price_rebate": (prepare, apply_fixed_price_rebate),
    "calculate_margin_percent": (prepare, calculate_margin_percent),
}
