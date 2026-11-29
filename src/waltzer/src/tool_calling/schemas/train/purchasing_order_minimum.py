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
        minimum = rng.randrange(1, 101)
        quantity = max(0, minimum + rng.randrange(-20, 21))
        yield {"quantity": str(quantity), "minimum": str(minimum)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(quantity, minimum):
    return (
        "meets the minimum"
        if int(quantity) >= int(minimum)
        else "does not meet the minimum"
    )


SUPPLIER_FLOORS = {
    "Beacon": {"USD": 180, "GBP": 140},
    "Cedar": {"USD": 240, "GBP": 185},
    "Elm": {"USD": 110, "GBP": 90},
    "Ivy": {"USD": 300, "GBP": 235},
}


def cases_calculate_quantity_shortfall(rng, count):
    for _ in range(count):
        target = rng.randint(5, 200)
        quantity = max(0, target + rng.randint(-40, 25))
        yield {"quantity": str(quantity), "target_units": str(target)}


def calculate_quantity_shortfall(quantity, target_units):
    return str(max(0, int(target_units) - int(quantity)))


def cases_round_quantity_to_case_pack(rng, count):
    for _ in range(count):
        yield {
            "quantity": str(rng.randint(1, 250)),
            "units_per_case": rng.choice(("4", "6", "8", "10", "12", "24")),
        }


def round_quantity_to_case_pack(quantity, units_per_case):
    pack = int(units_per_case)
    return str(((int(quantity) + pack - 1) // pack) * pack)


def cases_lookup_supplier_order_floor(rng, count):
    for _ in range(count):
        yield {
            "supplier_id": rng.choice(tuple(SUPPLIER_FLOORS)),
            "currency": rng.choice(("USD", "GBP")),
        }


def lookup_supplier_order_floor(supplier_id, currency):
    return f"{currency} {SUPPLIER_FLOORS[supplier_id][currency]}.00"


def cases_check_inventory_cap(rng, count):
    for _ in range(count):
        limit = rng.randint(10, 240)
        yield {"quantity": str(limit + rng.randint(-8, 8)), "maximum": str(limit)}


def check_inventory_cap(quantity, maximum):
    return "fits" if int(quantity) < int(maximum) else "does not fit"


SCHEMA = Schema(
    id="purchasing_order_minimum",
    tools=(
        Tool(
            id="purchasing_order_minimum",
            names=(
                "check_order_minimum",
                "assess_minimum_quantity",
                "compare_order_to_minimum",
                "order_meets_minimum",
                "check_minimum_order_quantity",
                "evaluate_order_quantity",
                "verify_quantity_minimum",
                "test_order_minimum",
                "get_minimum_order_status",
                "compare_quantity_with_minimum",
            ),
            descriptions=(
                "Check whether an order quantity is at least the minimum.",
                "Compare quantity against an inclusive minimum order quantity.",
                "Determine whether the given quantity meets or exceeds the order minimum.",
                "Report whether an order satisfies the minimum, including equality.",
                "Check the order quantity against the minimum with equality qualifying.",
                "Return whether the quantity is at least the specified minimum.",
                "Assess if the order quantity meets the inclusive minimum.",
                "Compare an order’s quantity to its minimum and report whether it qualifies.",
                "Determine if the quantity satisfies the minimum order requirement, including equality.",
                "Evaluate whether the specified quantity reaches the inclusive order minimum.",
            ),
            parameters=(
                Parameter(names=("quantity", "order_quantity")),
                Parameter(names=("minimum", "minimum_quantity")),
            ),
        ),
        Tool(
            id="round_quantity_to_case_pack",
            names=("round_quantity_to_case_pack",),
            descriptions=("Round a requested quantity up to a full case multiple.",),
            parameters=(Parameter(("quantity",)), Parameter(("units_per_case",))),
        ),
        Tool(
            id="lookup_supplier_order_floor",
            names=("lookup_supplier_order_floor",),
            descriptions=("Return the supplier's minimum invoice value.",),
            parameters=(Parameter(("supplier_id",)), Parameter(("currency",))),
        ),
        Tool(
            id="check_inventory_cap",
            names=("check_inventory_cap",),
            descriptions=("Check whether a quantity fits below a storage maximum.",),
            parameters=(Parameter(("quantity",)), Parameter(("maximum",))),
        ),
        Tool(
            id="calculate_quantity_shortfall",
            names=("calculate_quantity_shortfall",),
            descriptions=("Return units still needed to reach a given target.",),
            parameters=(Parameter(("quantity",)), Parameter(("target_units",))),
        ),
    ),
    tasks=(
        Task(
            id="minimum",
            traces=(
                (
                    User(
                        (
                            "The order is for {quantity} units and the minimum is {minimum} units. Does it meet the minimum? Equality qualifies.",
                            "Check whether {quantity} units satisfy a minimum order of {minimum} units, inclusive.",
                            "Does an order of {quantity} units reach the {minimum}-unit minimum? Equal quantities qualify.",
                            "Compare {quantity} units with the inclusive minimum of {minimum} units; does the order qualify?",
                            "Is {quantity} units at least the required {minimum} units?",
                            "The minimum order is {minimum} units. Determine whether {quantity} units meet it, including equality.",
                            "Check an order of {quantity} units against a {minimum}-unit minimum; meeting it exactly counts.",
                            "With a minimum of {minimum} units, does the {quantity}-unit order satisfy it at or above the limit?",
                            "Assess whether {quantity} units meet the minimum of {minimum} units, with equality accepted.",
                            "Is the order quantity {quantity} units greater than or equal to the {minimum}-unit minimum?",
                            "For {quantity} units ordered and {minimum} units minimum, decide if the inclusive requirement is met.",
                            "Determine if an order for {quantity} units meets a {minimum}-unit minimum; equality is sufficient.",
                        )
                    ),
                    Call("purchasing_order_minimum"),
                    Assistant(("The order {result}.", "It {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_quantity_shortfall",
            traces=(
                (
                    User(
                        (
                            "We entered {quantity} units and need at least {target_units}. How many more units should we add?",
                            "The order already contains {quantity} units. Give the extra units needed to reach {target_units}, or zero if it is sufficient.",
                        )
                    ),
                    Call("calculate_quantity_shortfall"),
                    Assistant(("Add {result} units.", "{result}")),
                ),
            ),
            cases=cases_calculate_quantity_shortfall,
        ),
        Task(
            id="round_quantity_to_case_pack",
            traces=(
                (
                    User(
                        (
                            "I need at least {quantity} units, but they ship in whole cases of {units_per_case}. How many units should I order?",
                            "Round an order for {quantity} units up to the nearest whole case of {units_per_case} units and give the revised unit count.",
                        )
                    ),
                    Call("round_quantity_to_case_pack"),
                    Assistant(("Order {result} units.", "{result}")),
                ),
            ),
            cases=cases_round_quantity_to_case_pack,
        ),
        Task(
            id="lookup_supplier_order_floor",
            traces=(
                (
                    User(
                        (
                            "What is the minimum invoice value in {currency} for supplier {supplier_id}?",
                            "Read the sample purchasing terms for {supplier_id}. What {currency} order value must we reach?",
                        )
                    ),
                    Call("lookup_supplier_order_floor"),
                    Assistant(("The minimum invoice is {result}.", "{result}")),
                ),
            ),
            cases=cases_lookup_supplier_order_floor,
        ),
        Task(
            id="check_inventory_cap",
            traces=(
                (
                    User(
                        (
                            "The intended stock quantity is {quantity}; it must stay strictly below {maximum}. Does it fit?",
                            "Can the storage location accept a quantity of {quantity} under its exclusive {maximum}-unit limit?",
                        )
                    ),
                    Call("check_inventory_cap"),
                    Assistant(("The quantity {result}.", "{result}")),
                ),
            ),
            cases=cases_check_inventory_cap,
        ),
    ),
)


SIMULATIONS = {
    "purchasing_order_minimum": (prepare, resolve),
    "calculate_quantity_shortfall": (prepare, calculate_quantity_shortfall),
    "round_quantity_to_case_pack": (prepare, round_quantity_to_case_pack),
    "lookup_supplier_order_floor": (prepare, lookup_supplier_order_floor),
    "check_inventory_cap": (prepare, check_inventory_cap),
}
