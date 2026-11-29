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
        size = rng.randint(50, 65)
        names = rng.sample(("A", "B", "C", "D", "E"), 3)
        ranges = [(size - rng.randint(0, 3), size + rng.randint(0, 3))]
        ranges += [(size - 10, size - 5), (size + 5, size + 10)]
        rng.shuffle(ranges)
        yield {
            "measurement": str(size),
            "equipment": "; ".join(
                f"{name}: {low}-{high} cm" for name, (low, high) in zip(names, ranges)
            ),
        }


def prepare(*, task_id, case):
    measurement = int(case["measurement"])
    for entry in case["equipment"].split("; "):
        name, bounds = entry.split(": ")
        low, high = map(int, bounds.removesuffix(" cm").split("-"))
        if low <= measurement <= high:
            return Decision(fields=case, arguments={"item": name})


def resolve(item):
    return f"Selected equipment: {item}."


_HELMET_SPECS = {
    "A": (312, "ratchet dial"),
    "B": (285, "sliding buckle"),
    "C": (346, "dual-wheel dial"),
    "D": (297, "hook-and-loop strap"),
    "E": (324, "cam lever"),
}


def helmet_model_cases(rng, count):
    for _ in range(count):
        yield {"helmet_model": rng.choice(tuple(_HELMET_SPECS))}


def head_measurement_cases(rng, count):
    for _ in range(count):
        yield {"measurement": str(rng.randint(46, 67))}


def helmet_width_cases(rng, count):
    for index in range(count):
        names = rng.sample(tuple(_HELMET_SPECS), 3)
        widest = rng.randrange(5, 11)
        widths = [
            widest,
            widest if index % 3 == 0 else rng.randrange(1, widest),
            rng.randrange(1, widest),
        ]
        rng.shuffle(widths)
        lows = [rng.randrange(47, 61) for _ in widths]
        yield {
            "equipment": "; ".join(
                f"{name}: {low}-{low + width} cm"
                for name, low, width in zip(names, lows, widths)
            )
        }


def resolve_helmet_widths(equipment):
    widths = {}
    for entry in equipment.split("; "):
        name, bounds = entry.split(": ")
        lower, upper = map(int, bounds.removesuffix(" cm").split("-"))
        widths[name] = upper - lower
    largest = max(widths.values())
    listing = ", ".join(f"{name}: {width} cm" for name, width in widths.items())
    widest = ", ".join(name for name, width in widths.items() if width == largest)
    return f"{listing}; widest: {widest}"


def resolve_helmet_weight(helmet_model):
    return f"{_HELMET_SPECS[helmet_model][0]} g"


def resolve_inches(measurement):
    return f"{int(measurement) / 2.54:.2f} in"


def resolve_helmet_adjuster(helmet_model):
    return _HELMET_SPECS[helmet_model][1]


SCHEMA = Schema(
    id="sports_equipment_fit",
    tools=(
        Tool(
            id="sports_equipment_fit",
            names=(
                "select_fitting_equipment",
                "record_equipment_choice",
                "report_equipment_choice",
                "submit_equipment_choice",
                "register_selected_equipment",
                "announce_selected_equipment",
                "declare_equipment_choice",
                "save_equipment_selection",
                "set_selected_equipment",
                "report_selected_item",
            ),
            descriptions=(
                "Record the selected equipment ID.",
                "Report the chosen equipment item.",
                "Submit the identifier of the selected equipment.",
                "Register the chosen equipment item.",
                "Announce the supplied equipment selection.",
                "Declare the selected item by its identifier.",
                "Save the identifier of the chosen item.",
                "Set the selected equipment to the supplied item.",
                "Report the selected equipment by name.",
                "Record which equipment item was chosen.",
            ),
            parameters=(Parameter(names=("item", "equipment_id")),),
        ),
        Tool(
            id="lookup_helmet_weight",
            names=("lookup_helmet_weight",),
            descriptions=("Return the weight of a helmet model in grams.",),
            parameters=(Parameter(("helmet_model",)),),
        ),
        Tool(
            id="convert_head_size_to_inches",
            names=("convert_head_size_to_inches",),
            descriptions=("Convert head circumference from centimeters to inches.",),
            parameters=(Parameter(("measurement",)),),
        ),
        Tool(
            id="check_helmet_adjuster_type",
            names=("check_helmet_adjuster_type",),
            descriptions=("Show which adjustment system a helmet model uses.",),
            parameters=(Parameter(("helmet_model",)),),
        ),
        Tool(
            id="compare_helmet_range_widths",
            names=("compare_helmet_range_widths",),
            descriptions=("Compare helmet size ranges by their total width.",),
            parameters=(Parameter(("equipment",)),),
        ),
    ),
    tasks=(
        Task(
            id="fit",
            traces=(
                (
                    User(
                        (
                            "Head circumference is {measurement} cm. Helmet ranges: {equipment}. Select the helmet whose inclusive size range fits; exactly one fits.",
                            "Which helmet fits a {measurement} cm head? The ranges are {equipment}; endpoints are inclusive and exactly one fits.",
                            "Choose the one fitting helmet for a head circumference of {measurement} cm from {equipment}. Treat each range as inclusive; exactly one fits.",
                            "A head measures {measurement} cm around. Helmet sizes: {equipment}. Select the sole fit, counting both range endpoints.",
                            "From {equipment}, find the helmet whose inclusive range contains {measurement} cm. Exactly one fits this head circumference.",
                            "Helmet ranges are {equipment}, and the head circumference is {measurement} cm. Which single helmet fits, including endpoints?",
                            "Select the unique helmet fitting a {measurement} cm head using these inclusive ranges: {equipment}.",
                            "The circumference is {measurement} cm; available helmet ranges are {equipment}. Exactly one fits when bounds are inclusive. Identify it.",
                            "Determine which helmet fits: head {measurement} cm, ranges {equipment}. Include both endpoints; there is exactly one match.",
                            "For a {measurement} cm head, pick the only fitting helmet among {equipment}, with range boundaries included.",
                            "Use inclusive size ranges {equipment} to select the one helmet that fits a head circumference of {measurement} cm; exactly one fits.",
                        )
                    ),
                    Call("sports_equipment_fit"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="compare_helmet_range_widths",
            traces=(
                (
                    User(
                        (
                            "Compare the adjustment spans in these helmet ranges: {equipment}. Give each upper-minus-lower width in cm and name all models with the greatest span.",
                            "For {equipment}, how many centimeters of adjustment does each helmet offer? Identify every model tied for the widest range.",
                        )
                    ),
                    Call("compare_helmet_range_widths"),
                    Assistant(("{result}.", "Adjustment range comparison: {result}.")),
                ),
            ),
            cases=helmet_width_cases,
        ),
        Task(
            id="lookup_helmet_weight",
            traces=(
                (
                    User(
                        (
                            "What does helmet model {helmet_model} weigh in the sample catalog? Give the mass in grams.",
                            "Find the listed weight in grams for helmet {helmet_model}.",
                        )
                    ),
                    Call("lookup_helmet_weight"),
                    Assistant(
                        ("Listed weight: {result}.", "The helmet weighs {result}.")
                    ),
                ),
            ),
            cases=helmet_model_cases,
        ),
        Task(
            id="convert_head_size_to_inches",
            traces=(
                (
                    User(
                        (
                            "Convert a head circumference of {measurement} cm to inches, rounded to two decimals.",
                            "How many inches around is a {measurement} cm head? Give two decimal places.",
                        )
                    ),
                    Call("convert_head_size_to_inches"),
                    Assistant(
                        ("Head circumference: {result}.", "That converts to {result}.")
                    ),
                ),
            ),
            cases=head_measurement_cases,
        ),
        Task(
            id="check_helmet_adjuster_type",
            traces=(
                (
                    User(
                        (
                            "What mechanism adjusts helmet model {helmet_model} in the sample catalog?",
                            "Read the type of sizing mechanism fitted to helmet {helmet_model}.",
                        )
                    ),
                    Call("check_helmet_adjuster_type"),
                    Assistant(
                        (
                            "Adjustment system: {result}.",
                            "The catalog lists a {result}.",
                        )
                    ),
                ),
            ),
            cases=helmet_model_cases,
        ),
    ),
)


SIMULATIONS = {
    "sports_equipment_fit": (prepare, resolve),
    "compare_helmet_range_widths": (direct_case, resolve_helmet_widths),
    "lookup_helmet_weight": (direct_case, resolve_helmet_weight),
    "convert_head_size_to_inches": (direct_case, resolve_inches),
    "check_helmet_adjuster_type": (direct_case, resolve_helmet_adjuster),
}
