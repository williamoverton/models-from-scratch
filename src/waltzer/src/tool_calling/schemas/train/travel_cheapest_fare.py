from decimal import Decimal, ROUND_HALF_UP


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
        names = rng.sample(("Amber", "Birch", "Cedar", "Delta", "Elm", "Fjord"), 3)
        if rng.choice((True, False)):
            lowest = rng.randint(5, 79)
            prices = [lowest, lowest, rng.randint(lowest + 1, 80)]
        else:
            prices = rng.sample(range(5, 81), 3)
        offers = list(zip(names, prices))
        rng.shuffle(offers)
        yield {"fares": ", ".join(f"{name}=${price}" for name, price in offers)}


def prepare(*, task_id, case):
    offers = (entry.strip().split("=$") for entry in case["fares"].split(","))
    name, _ = min(
        ((name, int(price)) for name, price in offers),
        key=lambda item: (item[1], item[0]),
    )
    return Decision(fields=case, arguments={"fare": name})


REFUND_RULES = {
    "Amber": "nonrefundable",
    "Birch": "fully refundable before departure",
    "Cedar": "refundable before departure with a $10 deduction",
    "Delta": "fully refundable up to 24 hours before departure",
}


def refund_cases(rng, count):
    for _ in range(count):
        fare_a, fare_b = rng.sample(tuple(REFUND_RULES), 2)
        yield {"fare_a": fare_a, "fare_b": fare_b}


def booking_fee_cases(rng, count):
    for _ in range(count):
        price = Decimal(rng.randint(500, 15000)).scaleb(-2)
        fee = Decimal(rng.randint(0, 1200)).scaleb(-2)
        yield {"price": f"{price:.2f}", "booking_fee": f"{fee:.2f}"}


def resolve_calculate_average_listed_fare(fares):
    prices = [Decimal(entry.split("=$", 1)[1]) for entry in fares.split(",")]
    average = (sum(prices) / len(prices)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"${average:.2f}"


def resolve_sort_fare_names(fares):
    names = (entry.strip().split("=", 1)[0] for entry in fares.split(","))
    return ", ".join(sorted(names))


def resolve_compare_fare_refund_rules(fare_a, fare_b):
    return f"{fare_a}: {REFUND_RULES[fare_a]}; {fare_b}: {REFUND_RULES[fare_b]}"


def resolve_estimate_fare_with_booking_fee(price, booking_fee):
    return f"${Decimal(price) + Decimal(booking_fee):.2f}"


SCHEMA = Schema(
    id="travel_cheapest_fare",
    tools=(
        Tool(
            id="travel_cheapest_fare",
            names=(
                "report_selected_fare",
                "identify_fare",
                "return_selected_fare",
                "state_fare_choice",
                "show_selected_fare",
                "report_fare_choice",
                "name_selected_fare",
                "display_fare_choice",
                "present_selected_fare",
                "provide_selected_fare",
            ),
            descriptions=(
                "Report the supplied selected fare name.",
                "Return a selected fare name without booking.",
                "State the chosen fare by name.",
                "Present the provided fare selection.",
                "Identify the fare already selected by name.",
                "Show the supplied fare choice.",
                "Return the name of a chosen fare.",
                "Report a fare selection without purchasing it.",
                "Display the provided selected fare name.",
                "Provide the chosen fare name without making a reservation.",
            ),
            parameters=(Parameter(names=("fare", "fare_name")),),
        ),
        Tool(
            id="calculate_average_listed_fare",
            names=("calculate_average_listed_fare",),
            descriptions=(
                "Return the average price of the listed fares without selecting a fare.",
            ),
            parameters=(Parameter(("fares",)),),
        ),
        Tool(
            id="sort_fare_names",
            names=("sort_fare_names",),
            descriptions=(
                "Sort fare labels alphabetically without examining their prices.",
            ),
            parameters=(Parameter(("fares",)),),
        ),
        Tool(
            id="compare_fare_refund_rules",
            names=("compare_fare_refund_rules",),
            descriptions=("Compare the refund rules of two named fare products.",),
            parameters=(Parameter(("fare_a",)), Parameter(("fare_b",))),
        ),
        Tool(
            id="estimate_fare_with_booking_fee",
            names=("estimate_fare_with_booking_fee",),
            descriptions=("Add a specified booking fee to one fare amount.",),
            parameters=(Parameter(("price",)), Parameter(("booking_fee",))),
        ),
    ),
    tasks=(
        Task(
            id="cheapest",
            traces=(
                (
                    User(
                        (
                            "The listed fares are {fares}. Select the cheapest fare; break any price ties alphabetically by name.",
                            "Choose the least expensive fare from {fares}; if tied, choose the alphabetically first name.",
                            "From {fares}, report the lowest-priced fare name; resolve price ties alphabetically by name.",
                            "Which fare in {fares} costs least? Select the alphabetically first name if prices tie.",
                            "Compare the named prices {fares} and choose the cheapest, breaking ties by alphabetical name.",
                            "Select a fare from {fares} with minimum price; tied names are ordered alphabetically.",
                            "For the offers {fares}, identify the least expensive fare, choosing alphabetically first among ties.",
                            "Find the cheapest name in {fares}; use alphabetical order to decide any price tie.",
                            "Report the fare name with the lowest price in {fares}, or the alphabetically first if tied.",
                            "Among {fares}, choose by price first and alphabetical fare name second.",
                            "Which named offer is cheapest in {fares}? If multiple share that price, select the first alphabetically.",
                            "Rank the fares {fares} by price then name alphabetically and select the first name.",
                        )
                    ),
                    Call("travel_cheapest_fare"),
                    Assistant(("The selected fare is {result}.", "Choose {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_average_listed_fare",
            traces=(
                (
                    User(
                        (
                            "What is the mean price of {fares}? Count each offer once, even when prices match, and round to cents.",
                            "Average the prices in {fares}, including separate offers at the same price. Give the amount to the nearest cent.",
                        )
                    ),
                    Call("calculate_average_listed_fare"),
                    Assistant(
                        (
                            "The average fare is {result}.",
                            "Mean listed price: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sort_fare_names",
            traces=(
                (
                    User(
                        (
                            "Put the fare names in {fares} in alphabetical order without considering prices.",
                            "From {fares}, give me just the labels sorted A to Z.",
                        )
                    ),
                    Call("sort_fare_names"),
                    Assistant(
                        (
                            "Alphabetical fare labels: {result}.",
                            "In name order: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="compare_fare_refund_rules",
            traces=(
                (
                    User(
                        (
                            "How do the sample refund conditions differ for fares {fare_a} and {fare_b}?",
                            "List the refund terms for {fare_a} and {fare_b} from the sample fare registry.",
                        )
                    ),
                    Call("compare_fare_refund_rules"),
                    Assistant(
                        (
                            "The refund terms are {result}.",
                            "Sample refund comparison: {result}.",
                        )
                    ),
                ),
            ),
            cases=refund_cases,
        ),
        Task(
            id="estimate_fare_with_booking_fee",
            traces=(
                (
                    User(
                        (
                            "A fare costs ${price} and the booking fee is ${booking_fee}. What is the total?",
                            "What would I pay for the ${price} fare after adding a ${booking_fee} reservation fee?",
                        )
                    ),
                    Call("estimate_fare_with_booking_fee"),
                    Assistant(
                        ("The total is {result}.", "Fare including the fee: {result}.")
                    ),
                ),
            ),
            cases=booking_fee_cases,
        ),
    ),
)


def resolve(fare):
    return fare


SIMULATIONS = {
    "travel_cheapest_fare": (prepare, resolve),
    "calculate_average_listed_fare": (
        direct_case,
        resolve_calculate_average_listed_fare,
    ),
    "sort_fare_names": (direct_case, resolve_sort_fare_names),
    "compare_fare_refund_rules": (direct_case, resolve_compare_fare_refund_rules),
    "estimate_fare_with_booking_fee": (
        direct_case,
        resolve_estimate_fare_with_booking_fee,
    ),
}
