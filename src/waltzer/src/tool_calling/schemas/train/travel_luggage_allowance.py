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


ALLOWANCES = {
    "Saver": "1 cabin bag, 7 kg",
    "Standard": "1 cabin bag, 10 kg and 1 checked bag, 20 kg",
    "Flex": "1 cabin bag, 10 kg and 2 checked bags, 23 kg each",
    "Basic": "1 personal item, 5 kg",
}


def cases(rng, count):
    for _ in range(count):
        yield {"fare": rng.choice(tuple(ALLOWANCES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(fare):
    return f"{fare}: {ALLOWANCES[fare]}"


# Sample extra-bag prices by tier: up to 10 kg, up to 20 kg, up to 30 kg.
EXTRA_BAG_FEES = {
    "Saver": (24, 36, 58),
    "Standard": (18, 31, 47),
    "Flex": (10, 20, 35),
    "Basic": (32, 49, 68),
}
BAG_DROP_DESKS = {
    ("North", "Cloudwing"): "N12–N14",
    ("South", "Cloudwing"): "S04–S06",
    ("East", "Silver Kite"): "E05–E08",
    ("South", "Silver Kite"): "S18–S20",
    ("North", "Osprey Air"): "N21–N24",
}
MEASUREMENT_METHODS = {
    "Cloudwing": "Use the airport sizing frame with wheels and handles included",
    "Silver Kite": "Measure the outside length, width, and height at the widest points, including wheels and handles",
    "Osprey Air": "Close the bag and check it in the sizing frame with retractable handles stowed",
}


def extra_bag_cases(rng, count):
    for _ in range(count):
        yield {
            "fare": rng.choice(tuple(EXTRA_BAG_FEES)),
            "bag_weight": str(rng.randint(1, 30)),
        }


def bag_drop_cases(rng, count):
    for _ in range(count):
        terminal, carrier = rng.choice(tuple(BAG_DROP_DESKS))
        yield {"terminal": terminal, "carrier": carrier}


def weight_cases(rng, count):
    for _ in range(count):
        yield {"kilograms": f"{rng.randint(1, 120) / 4:g}"}


def measurement_cases(rng, count):
    for _ in range(count):
        yield {"carrier": rng.choice(tuple(MEASUREMENT_METHODS))}


def resolve_estimate_extra_bag_fee(fare, bag_weight):
    tier = (int(bag_weight) - 1) // 10
    return f"${EXTRA_BAG_FEES[fare][tier]:.2f}"


def resolve_lookup_baggage_drop_location(terminal, carrier):
    return BAG_DROP_DESKS[terminal, carrier]


def resolve_convert_baggage_weight(kilograms):
    return f"{float(kilograms) / 0.45359237:.2f} lb"


def resolve_lookup_carryon_measurement_method(carrier):
    return MEASUREMENT_METHODS[carrier]


SCHEMA = Schema(
    id="travel_luggage_allowance_lookup",
    tools=(
        Tool(
            id="travel_luggage_allowance_lookup",
            names=(
                "get_luggage_allowance",
                "lookup_fare_baggage",
                "lookup_luggage_allowance",
                "get_fare_baggage",
                "find_fare_allowance",
                "retrieve_baggage_allowance",
                "check_fare_luggage",
                "show_fare_allowance",
                "get_sample_baggage",
                "lookup_sample_luggage",
            ),
            descriptions=(
                "Look up luggage allowance for a fare in the sample registry.",
                "Retrieve the sample baggage allowance for a named fare.",
                "Find the sample fare’s permitted baggage.",
                "Return the luggage allowance associated with a sample fare.",
                "Check the sample registry for a fare’s baggage allowance.",
                "Show baggage limits recorded for a sample fare.",
                "Get the sample luggage allowance by fare name.",
                "Look up a named fare’s sample baggage limits.",
                "Retrieve baggage details for a sample fare.",
                "Report the sample registry allowance for a given fare.",
            ),
            parameters=(Parameter(names=("fare", "fare_name")),),
        ),
        Tool(
            id="estimate_extra_bag_fee",
            names=("estimate_extra_bag_fee",),
            descriptions=(
                "Estimate the charge to add a bag of a specified weight to a fare.",
            ),
            parameters=(Parameter(("fare",)), Parameter(("bag_weight",))),
        ),
        Tool(
            id="lookup_baggage_drop_location",
            names=("lookup_baggage_drop_location",),
            descriptions=("Find the bag-drop desk for a terminal and carrier.",),
            parameters=(Parameter(("terminal",)), Parameter(("carrier",))),
        ),
        Tool(
            id="convert_baggage_weight",
            names=("convert_baggage_weight",),
            descriptions=("Convert a baggage weight from kilograms to pounds.",),
            parameters=(Parameter(("kilograms",)),),
        ),
        Tool(
            id="lookup_carryon_measurement_method",
            names=("lookup_carryon_measurement_method",),
            descriptions=(
                "Show how carry-on dimensions are measured for a carrier without returning limits.",
            ),
            parameters=(Parameter(("carrier",)),),
        ),
    ),
    tasks=(
        Task(
            id="allowance",
            traces=(
                (
                    User(
                        (
                            "What is the sample luggage allowance for the {fare} fare?",
                            "Look up the baggage allowance for the sample {fare} fare.",
                            "Find the baggage limits listed for fare {fare} in the sample registry.",
                            "For the sample fare {fare}, what luggage is permitted?",
                            "Retrieve the sample registry baggage allowance associated with {fare}.",
                            "How much luggage does the sample {fare} fare allow?",
                            "Show the sample baggage allowance for fare {fare}.",
                            "Consult the sample fare registry and report the luggage allowance for {fare}.",
                            "Which baggage allowance applies to the sample {fare} fare?",
                            "Give the luggage limits recorded for {fare} in the sample registry.",
                            "What baggage does the sample registry specify for {fare}?",
                            "Identify the allowance for luggage under the sample fare named {fare}.",
                        )
                    ),
                    Call("travel_luggage_allowance_lookup"),
                    Assistant(
                        ("The allowance is {result}.", "Sample registry: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="estimate_extra_bag_fee",
            traces=(
                (
                    User(
                        (
                            "What does it cost to add one {bag_weight} kg checked bag to the sample {fare} fare?",
                            "Quote the fee for a single extra checked bag weighing {bag_weight} kg on the {fare} fare, using the sample charges.",
                        )
                    ),
                    Call("estimate_extra_bag_fee"),
                    Assistant(
                        (
                            "The extra bag costs {result}.",
                            "Estimated bag fee: {result}.",
                        )
                    ),
                ),
            ),
            cases=extra_bag_cases,
        ),
        Task(
            id="lookup_baggage_drop_location",
            traces=(
                (
                    User(
                        (
                            "In the sample airport directory, which bag-drop desks serve {carrier} in terminal {terminal}?",
                            "Where should I drop my checked bag for {carrier} at the sample airport’s {terminal} terminal?",
                        )
                    ),
                    Call("lookup_baggage_drop_location"),
                    Assistant(
                        ("Use desks {result}.", "Sample bag-drop location: {result}.")
                    ),
                ),
            ),
            cases=bag_drop_cases,
        ),
        Task(
            id="convert_baggage_weight",
            traces=(
                (
                    User(
                        (
                            "Convert a bag weighing {kilograms} kg to pounds, rounded to two decimal places.",
                            "What is {kilograms} kilograms of luggage in pounds? Give two decimal places.",
                        )
                    ),
                    Call("convert_baggage_weight"),
                    Assistant(
                        ("The bag weighs {result}.", "Equivalent weight: {result}.")
                    ),
                ),
            ),
            cases=weight_cases,
        ),
        Task(
            id="lookup_carryon_measurement_method",
            traces=(
                (
                    User(
                        (
                            "How does sample carrier {carrier} check carry-on dimensions? I want the method, not the size limit.",
                            "Tell me the carry-on measuring procedure for {carrier} in the sample rules, without listing numerical limits.",
                        )
                    ),
                    Call("lookup_carryon_measurement_method"),
                    Assistant(("Sample procedure: {result}.", "{result}.")),
                ),
            ),
            cases=measurement_cases,
        ),
    ),
)


SIMULATIONS = {
    "travel_luggage_allowance_lookup": (prepare, resolve),
    "estimate_extra_bag_fee": (prepare, resolve_estimate_extra_bag_fee),
    "lookup_baggage_drop_location": (prepare, resolve_lookup_baggage_drop_location),
    "convert_baggage_weight": (prepare, resolve_convert_baggage_weight),
    "lookup_carryon_measurement_method": (
        prepare,
        resolve_lookup_carryon_measurement_method,
    ),
}
