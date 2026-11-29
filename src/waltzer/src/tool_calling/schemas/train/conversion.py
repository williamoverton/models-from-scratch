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
        yield {"metres": str(rng.randrange(1, 1001)), "unit": rng.choice(("cm", "mm"))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


UNIT_LABELS = {
    "mm": "millimetres",
    "cm": "centimetres",
    "m": "metres",
    "km": "kilometres",
}
AREA_FACTORS = {
    "cm²": Decimal("10000"),
    "mm²": Decimal("1000000"),
    "ha": Decimal("0.0001"),
}


def label_cases(rng, count):
    for _ in range(count):
        yield {
            "unit": rng.choice(tuple(UNIT_LABELS)),
            "value": str(rng.randint(2, 900)),
        }


def prepare_label(*, task_id, case):
    return Decision(fields=case, arguments={"unit": case["unit"]})


def resolve_label(unit):
    return UNIT_LABELS[unit]


def area_cases(rng, count):
    for _ in range(count):
        yield {
            "square_metres": str(rng.randint(1, 50000)),
            "area_unit": rng.choice(tuple(AREA_FACTORS)),
        }


def resolve_area(square_metres, area_unit):
    return f"{Decimal(square_metres) * AREA_FACTORS[area_unit]} {area_unit}"


def scale_cases(rng, count):
    for _ in range(count):
        yield {
            "map_centimetres": f"{rng.randint(5, 300) / 10:.1f}",
            "scale_ratio": f"1:{rng.choice((500, 1250, 2500, 5000, 25000))}",
        }


def resolve_scale(map_centimetres, scale_ratio):
    denominator = int(scale_ratio.split(":")[1])
    metres = Decimal(map_centimetres) * denominator / 100
    return f"{metres:g} m"


def rounding_cases(rng, count):
    for _ in range(count):
        yield {
            "metres": f"{rng.randint(1000, 99999) / 1000:.3f}",
            "decimal_places": str(rng.randint(0, 2)),
        }


def resolve_rounding(metres, decimal_places):
    rounded = Decimal(metres).quantize(
        Decimal(1).scaleb(-int(decimal_places)), rounding=ROUND_HALF_UP
    )
    return f"{rounded} m"


SCHEMA = Schema(
    id="length_conversion",
    tools=(
        Tool(
            id="length_conversion",
            names=(
                "convert_length",
                "length_in",
                "convert_metres_to_metric_unit",
                "calculate_metric_length",
                "express_metres_in_unit",
                "convert_metre_measurement",
                "compute_centimetres_or_millimetres",
                "convert_metres_to_smaller_unit",
                "find_metric_length_conversion",
                "translate_metre_length",
            ),
            descriptions=(
                "Convert a length in metres to centimetres or millimetres.",
                "Express a metre measurement in a smaller metric unit.",
                "Multiply metres by 100 for centimetres or 1000 for millimetres.",
                "Convert the supplied metre value to the requested cm or mm unit.",
                "Calculate the equivalent length in centimetres or millimetres from metres.",
                "Express a whole number of metres in the selected smaller metric unit.",
                "Find the cm or mm equivalent of a length specified in metres.",
                "Convert metres to cm using 100 per metre or mm using 1000 per metre.",
                "Compute a metric length conversion from metres to the requested unit.",
                "Return the numerical length in either centimetres or millimetres.",
            ),
            parameters=(
                Parameter(names=("metres", "length_m")),
                Parameter(names=("unit", "target_unit")),
            ),
        ),
        Tool(
            id="normalize_metric_unit_label",
            names=("normalize_metric_unit_label",),
            descriptions=(
                "Expand a metric unit abbreviation without changing any measurement.",
            ),
            parameters=(Parameter(("unit",)),),
        ),
        Tool(
            id="convert_square_metre_area",
            names=("convert_square_metre_area",),
            descriptions=("Convert a square-metre area to another area unit.",),
            parameters=(
                Parameter(("square_metres",)),
                Parameter(("area_unit",)),
            ),
        ),
        Tool(
            id="convert_map_scale_distance",
            names=("convert_map_scale_distance",),
            descriptions=(
                "Estimate real-world metres from a map length and scale ratio.",
            ),
            parameters=(
                Parameter(("map_centimetres",)),
                Parameter(("scale_ratio",)),
            ),
        ),
        Tool(
            id="round_metre_measurement",
            names=("round_metre_measurement",),
            descriptions=("Round a length in metres while keeping the original unit.",),
            parameters=(
                Parameter(("metres",)),
                Parameter(("decimal_places",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="convert",
            traces=(
                (
                    User(
                        (
                            "Convert {metres} metres to {unit}.",
                            "How many {unit} are in {metres} metres?",
                            "Express a length of {metres} metres in {unit}.",
                            "The measurement is {metres} metres; calculate its equivalent in {unit}.",
                            "In {unit}, what is the value of a {metres}-metre length?",
                            "Change the unit of this measurement from metres to {unit}: {metres} metres.",
                            "Please give the {unit} equivalent for {metres} metres.",
                            "A distance measures {metres} metres. Represent it using {unit} instead.",
                            "Find the numerical length in {unit} corresponding to {metres} metres.",
                            "Rewrite {metres} metres as a measurement in {unit}.",
                            "For a length of {metres} metres, determine the conversion into {unit}.",
                            "What does {metres} metres become when expressed in {unit}?",
                        )
                    ),
                    Call("length_conversion"),
                    Assistant(
                        (
                            "{metres} metres is {result} {unit}.",
                            "That is {result} {unit}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="unit_label",
            traces=(
                (
                    User(
                        (
                            "In “{value} {unit}”, write the unit out in full without converting the value.",
                            "What word should replace the abbreviation in the display label “{value} {unit}”? Keep the number as written.",
                        )
                    ),
                    Call("normalize_metric_unit_label"),
                    Assistant(("Use “{result}” for the unit.",)),
                ),
            ),
            cases=label_cases,
        ),
        Task(
            id="area",
            traces=(
                (
                    User(
                        (
                            "Convert the area {square_metres} square metres to {area_unit}.",
                            "Give {square_metres} m² in {area_unit}; this is an area, not a length.",
                        )
                    ),
                    Call("convert_square_metre_area"),
                    Assistant(("The equivalent area is {result}.",)),
                ),
            ),
            cases=area_cases,
        ),
        Task(
            id="map_distance",
            traces=(
                (
                    User(
                        (
                            "A path measures {map_centimetres} cm on a {scale_ratio} map. How long is it in metres on the ground?",
                            "At scale {scale_ratio}, what ground distance in metres does {map_centimetres} map centimetres represent?",
                        )
                    ),
                    Call("convert_map_scale_distance"),
                    Assistant(("Ground distance: {result}.",)),
                ),
            ),
            cases=scale_cases,
        ),
        Task(
            id="rounding",
            traces=(
                (
                    User(
                        (
                            "Round {metres} m to {decimal_places} decimal places, rounding ties up.",
                            "Keep the unit in metres and round {metres} to {decimal_places} places after the decimal; round halfway values upward.",
                        )
                    ),
                    Call("round_metre_measurement"),
                    Assistant(("Rounded measurement: {result}.",)),
                ),
            ),
            cases=rounding_cases,
        ),
    ),
)


def resolve(metres, unit):
    return str(int(metres) * {"cm": 100, "mm": 1000}[unit])


SIMULATIONS = {
    "length_conversion": (prepare, resolve),
    "normalize_metric_unit_label": (prepare_label, resolve_label),
    "convert_square_metre_area": (direct_case, resolve_area),
    "convert_map_scale_distance": (direct_case, resolve_scale),
    "round_metre_measurement": (direct_case, resolve_rounding),
}
