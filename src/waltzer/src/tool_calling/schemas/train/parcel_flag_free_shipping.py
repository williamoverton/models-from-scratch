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
        threshold = rng.randrange(40, 101, 10)
        totals = [
            rng.randrange(1, threshold),
            rng.randrange(1, threshold),
            threshold + rng.randrange(0, 31),
        ]
        ids = rng.sample(range(100, 999), 3)
        entries = list(zip(ids, totals))
        rng.shuffle(entries)
        yield {
            "threshold": str(threshold),
            "orders": "; ".join(f"O{number}: ${total}" for number, total in entries),
        }


def prepare(*, task_id, case):
    entries = [item.split(": $") for item in case["orders"].split("; ")]
    order = next(
        order for order, total in entries if int(total) >= int(case["threshold"])
    )
    return Decision(fields=case, arguments={"order": order})


def prepare_case(*, task_id, case):
    return Decision(fields=case, arguments=case)


ORDER_STANDARD_RATES = {  # cents per order
    "O125": 550,
    "O418": 725,
    "O702": 400,
    "O514": 875,
    "O688": 625,
    "O803": 500,
    "O914": 350,
    "O962": 975,
}
SERVICE_PREMIUMS = {"standard": 0, "priority": 375, "express": 650}
SURCHARGE_PER_KG = {"local": 75, "regional": 130, "remote": 225}  # cents
FREE_MINIMUMS = {"North": 50, "South": 60, "Coastal": 75, "Island": 100}
COUPON_TERMS = {
    "SAMPLE-LOCAL": "Local delivery only; standard service",
    "SAMPLE-WEEKEND": "Orders placed on Saturday or Sunday; standard service",
    "SAMPLE-NEW": "First order only; at least $45 before tax",
    "SAMPLE-BOX": "Orders containing at least two boxes; one use per customer",
}


def cart_cases(rng, count):
    for _ in range(count):
        order_ids = rng.sample(tuple(ORDER_STANDARD_RATES), rng.randint(2, 4))
        yield {
            "order_ids": ", ".join(order_ids),
            "service_code": rng.choice(tuple(SERVICE_PREMIUMS)),
        }


def resolve_cart(order_ids, service_code):
    extra = SERVICE_PREMIUMS[service_code]
    cents = sum(ORDER_STANDARD_RATES[order] + extra for order in order_ids.split(", "))
    return f"{cents // 100}.{cents % 100:02d}"


def surcharge_cases(rng, count):
    for _ in range(count):
        yield {
            "weight": str(rng.randint(1, 25)),
            "zone": rng.choice(tuple(SURCHARGE_PER_KG)),
        }


def resolve_surcharge(weight, zone):
    cents = int(weight) * SURCHARGE_PER_KG[zone]
    return f"{cents // 100}.{cents % 100:02d}"


def minimum_cases(rng, count):
    for _ in range(count):
        yield {"region": rng.choice(tuple(FREE_MINIMUMS))}


def resolve_minimum(region):
    return f"{FREE_MINIMUMS[region]}.00"


def coupon_cases(rng, count):
    for _ in range(count):
        yield {"coupon_code": rng.choice(tuple(COUPON_TERMS))}


def resolve_coupon(coupon_code):
    return COUPON_TERMS[coupon_code]


SCHEMA = Schema(
    id="parcel_flag_free_shipping",
    tools=(
        Tool(
            id="parcel_flag_free_shipping",
            names=(
                "report_free_shipping_order",
                "report_shipping_eligible_order",
                "report_free_shipping_flag",
                "acknowledge_shipping_eligibility",
                "confirm_order_shipping_flag",
                "report_flagged_shipping_order",
                "return_free_shipping_flag",
                "confirm_eligible_order_flag",
                "acknowledge_order_shipping_flag",
                "show_free_shipping_order",
            ),
            descriptions=(
                "Report a free-shipping flag for the specified order.",
                "Acknowledge the supplied order ID as flagged for free shipping.",
                "Return a simulated free-shipping flag for the given order.",
                "Confirm the selected order in a free-shipping flag message.",
                "Report the provided order as flagged for free shipping.",
                "Echo the order ID in a free-shipping flag acknowledgment.",
                "Present the selected order as flagged for free shipping.",
                "Output a free-shipping flag confirmation for the supplied order.",
                "Acknowledge a free-shipping flag for the specified order ID.",
                "Return a message identifying the order flagged for free shipping.",
            ),
            parameters=(Parameter(names=("order", "order_id")),),
        ),
        Tool(
            id="estimate_shipping_surcharge",
            names=("estimate_shipping_surcharge",),
            descriptions=(
                "Calculate a surcharge from the parcel weight and delivery zone.",
            ),
            parameters=(Parameter(("weight",)), Parameter(("zone",))),
        ),
        Tool(
            id="read_free_shipping_minimum",
            names=("read_free_shipping_minimum",),
            descriptions=("Look up the free-shipping minimum for a delivery region.",),
            parameters=(Parameter(("region",)),),
        ),
        Tool(
            id="preview_cart_shipping_total",
            names=("preview_cart_shipping_total",),
            descriptions=("Estimate shipping charges across multiple orders.",),
            parameters=(Parameter(("order_ids",)), Parameter(("service_code",))),
        ),
        Tool(
            id="list_shipping_coupon_terms",
            names=("list_shipping_coupon_terms",),
            descriptions=("Return the restrictions for a free-shipping coupon.",),
            parameters=(Parameter(("coupon_code",)),),
        ),
    ),
    tasks=(
        Task(
            id="flag",
            traces=(
                (
                    User(
                        (
                            "Orders: {orders}. Free shipping applies at ${threshold} or more. Flag the sole qualifying order.",
                            "From {orders}, mark the order eligible for free shipping at a minimum total of ${threshold}, including equality.",
                            "Flag the sole order in {orders} with a total at least ${threshold}, the free-shipping minimum.",
                            "For {orders}, mark the only free-shipping order; totals of ${threshold} or more qualify.",
                            "The free-shipping cutoff is ${threshold}, inclusive. Flag the qualifying order in {orders}.",
                            "Among {orders}, flag the sole order eligible for free shipping at ${threshold} or above.",
                            "Which order in {orders} qualifies for free shipping? Flag it; ${threshold} itself qualifies.",
                            "Given {orders} and an inclusive ${threshold} free-shipping threshold, flag the sole eligible order.",
                            "Select and flag the only order in {orders} whose total is at least ${threshold} for free shipping.",
                            "Free shipping starts at ${threshold}, including that amount. Flag the eligible order from {orders}.",
                            "Compare {orders} to ${threshold}: flag the sole order at or above that free-shipping minimum.",
                            "From these orders {orders}, flag the one whose total reaches the ${threshold} free-shipping cutoff or exceeds it.",
                        )
                    ),
                    Call("parcel_flag_free_shipping"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="cart",
            traces=(
                (
                    User(
                        (
                            "What would {service_code} shipping cost for sample orders {order_ids} combined? Just give me an estimate.",
                            "Estimate the combined charge to send orders {order_ids} at the {service_code} service level. Do not apply a shipping flag.",
                        )
                    ),
                    Call("preview_cart_shipping_total"),
                    Assistant(
                        (
                            "Estimated shipping total: ${result}.",
                            "Shipping for the cart would be ${result}.",
                        )
                    ),
                ),
            ),
            cases=cart_cases,
        ),
        Task(
            id="surcharge",
            traces=(
                (
                    User(
                        (
                            "What is the sample shipping surcharge for a parcel weighing {weight} kg going to the {zone} zone? Give the surcharge alone.",
                            "Estimate the extra weight-based charge, not the full price, for a {weight} kg parcel in the {zone} zone.",
                        )
                    ),
                    Call("estimate_shipping_surcharge"),
                    Assistant(("Estimated surcharge: ${result}.",)),
                ),
            ),
            cases=surcharge_cases,
        ),
        Task(
            id="minimum",
            traces=(
                (
                    User(
                        (
                            "What minimum cart subtotal qualifies for free shipping in the sample {region} region?",
                            "Look up the free-shipping threshold for {region} without flagging any order.",
                        )
                    ),
                    Call("read_free_shipping_minimum"),
                    Assistant(("Free shipping starts at ${result}.",)),
                ),
            ),
            cases=minimum_cases,
        ),
        Task(
            id="coupon",
            traces=(
                (
                    User(
                        (
                            "What restrictions apply to the sample free-shipping coupon {coupon_code}? Do not apply it.",
                            "Read the conditions for using coupon {coupon_code}; I only want the terms.",
                        )
                    ),
                    Call("list_shipping_coupon_terms"),
                    Assistant(("Coupon terms: {result}.",)),
                ),
            ),
            cases=coupon_cases,
        ),
    ),
)


def resolve(order):
    return f"Flagged order {order} for free shipping."


SIMULATIONS = {
    "parcel_flag_free_shipping": (prepare, resolve),
    "preview_cart_shipping_total": (prepare_case, resolve_cart),
    "estimate_shipping_surcharge": (prepare_case, resolve_surcharge),
    "read_free_shipping_minimum": (prepare_case, resolve_minimum),
    "list_shipping_coupon_terms": (prepare_case, resolve_coupon),
}
