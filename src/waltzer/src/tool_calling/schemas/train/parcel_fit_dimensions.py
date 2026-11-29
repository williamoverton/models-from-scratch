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
        limits = [rng.randrange(15, 61, 5) for _ in range(3)]
        sizes = [max(1, limit + rng.choice((-5, 0, 5))) for limit in limits]
        yield dict(
            zip(
                ("length", "width", "height", "max_length", "max_width", "max_height"),
                map(str, sizes + limits),
            )
        )


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def size_cases(rng, count):
    for _ in range(count):
        yield {side: str(rng.randint(5, 70)) for side in ("length", "width", "height")}


def prepare_girth(*, task_id, case):
    return Decision(
        fields=case, arguments={"width": case["width"], "height": case["height"]}
    )


def resolve_girth(width, height):
    return str(2 * (int(width) + int(height)))


def resolve_volume(length, width, height):
    return str(int(length) * int(width) * int(height))


def longest_cases(rng, count):
    for case in size_cases(rng, count):
        largest = max(map(int, case.values()))
        yield {**case, "max_side": str(largest + rng.choice((-4, -1, 0, 1, 4)))}


def resolve_longest(length, width, height, max_side):
    longest = max(int(length), int(width), int(height))
    status = "within the limit" if longest <= int(max_side) else "over the limit"
    return f"{longest} cm is {status}"


def padding_cases(rng, count):
    for case in size_cases(rng, count):
        yield {**case, "padding_cm": str(rng.randint(1, 8))}


def resolve_padding(length, width, height, padding_cm):
    allowance = 2 * int(padding_cm)
    return " × ".join(str(int(side) + allowance) for side in (length, width, height))


SCHEMA = Schema(
    id="parcel_dimension_fit",
    tools=(
        Tool(
            id="parcel_dimension_fit",
            names=(
                "check_parcel_fit",
                "compare_box_dimensions",
                "assess_parcel_dimensions",
                "check_dimension_limits",
                "evaluate_box_fit",
                "verify_parcel_size",
                "compare_parcel_limits",
                "determine_dimension_fit",
                "check_fixed_orientation_fit",
                "assess_shipment_size",
            ),
            descriptions=(
                "Compare each parcel dimension to its corresponding inclusive limit without rotation.",
                "Check length, width and height against matching maximums; equality fits and rotation is not allowed.",
                "Determine whether a parcel fits its dimension limits in the stated orientation.",
                "Evaluate each parcel measurement against its matching maximum without rotating it.",
                "Check fixed-orientation parcel fit, allowing measurements equal to their limits.",
                "Compare parcel length, width and height with their respective inclusive caps.",
                "Assess whether all three parcel dimensions stay within their corresponding limits.",
                "Verify box dimensions against their matching maximums with no rotation.",
                "Determine parcel size compliance using inclusive, axis-specific limits.",
                "Test whether a parcel fits the given length, width and height limits as oriented.",
            ),
            parameters=(
                Parameter(names=("length", "parcel_length")),
                Parameter(names=("width", "parcel_width")),
                Parameter(names=("height", "parcel_height")),
                Parameter(names=("max_length", "length_limit")),
                Parameter(names=("max_width", "width_limit")),
                Parameter(names=("max_height", "height_limit")),
            ),
        ),
        Tool(
            id="calculate_box_volume",
            names=("calculate_box_volume",),
            descriptions=("Return the volume enclosed by the stated dimensions.",),
            parameters=(
                Parameter(("length",)),
                Parameter(("width",)),
                Parameter(("height",)),
            ),
        ),
        Tool(
            id="check_longest_side_limit",
            names=("check_longest_side_limit",),
            descriptions=(
                "Check the longest side against the carrier's single-side limit.",
            ),
            parameters=(
                Parameter(("length",)),
                Parameter(("width",)),
                Parameter(("height",)),
                Parameter(("max_side",)),
            ),
        ),
        Tool(
            id="calculate_package_girth",
            names=("calculate_package_girth",),
            descriptions=("Double the sum of a box's width and height.",),
            parameters=(Parameter(("width",)), Parameter(("height",))),
        ),
        Tool(
            id="estimate_padding_allowance",
            names=("estimate_padding_allowance",),
            descriptions=("Add a padding margin to each side of a box.",),
            parameters=(
                Parameter(("length",)),
                Parameter(("width",)),
                Parameter(("height",)),
                Parameter(("padding_cm",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="fit",
            traces=(
                (
                    User(
                        (
                            "A parcel is {length} × {width} × {height} cm (length × width × height). Limits are {max_length} × {max_width} × {max_height} cm in that order. Does it fit? Equality is allowed; no rotation.",
                            "Check {length} cm length, {width} cm width and {height} cm height against respective limits {max_length}, {max_width}, {max_height} cm. Each may equal its limit; do not rotate.",
                            "Does a {length} × {width} × {height} cm parcel fit limits {max_length} × {max_width} × {max_height} cm, respectively? Equality fits; no rotation.",
                            "Compare length {length}, width {width}, height {height} cm to respective caps {max_length}, {max_width}, {max_height} cm. No rotation; equality is permitted.",
                            "Assess fixed-orientation fit: parcel L/W/H {length}/{width}/{height} cm, maximum L/W/H {max_length}/{max_width}/{max_height} cm; equal dimensions fit.",
                            "Are dimensions {length}, {width}, {height} cm within their matching limits {max_length}, {max_width}, {max_height} cm? Allow equality and prohibit rotation.",
                            "Check a parcel of length {length}, width {width}, height {height} cm against maximum length {max_length}, width {max_width}, height {max_height} cm. Equality counts; no turning.",
                            "With no rotation and inclusive limits, does {length} × {width} × {height} cm fit {max_length} × {max_width} × {max_height} cm in corresponding order?",
                            "Determine whether each of {length}, {width}, {height} cm is at most its respective limit {max_length}, {max_width}, {max_height} cm; do not rotate the parcel.",
                            "For L/W/H {length}/{width}/{height} cm and respective maxima {max_length}/{max_width}/{max_height} cm, report fit without rotation; equality is allowed.",
                            "Can the {length} × {width} × {height} cm box fit the corresponding {max_length} × {max_width} × {max_height} cm limits without rotation? Equal is acceptable.",
                            "Compare parcel axes {length}, {width}, {height} cm with corresponding limits {max_length}, {max_width}, {max_height} cm. Include equality; keep orientation fixed.",
                        )
                    ),
                    Call("parcel_dimension_fit"),
                    Assistant(("{result}", "{result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="girth",
            traces=(
                (
                    User(
                        (
                            "The carton is {length} × {width} × {height} cm (length × width × height). What is the girth around the width-by-height cross-section?",
                            "Find the perimeter around the cross-section of a {length} cm long carton that is {width} cm wide and {height} cm high.",
                        )
                    ),
                    Call("calculate_package_girth"),
                    Assistant(
                        (
                            "The girth is {result} cm.",
                            "Cross-section girth: {result} cm.",
                        )
                    ),
                ),
            ),
            cases=size_cases,
        ),
        Task(
            id="volume",
            traces=(
                (
                    User(
                        (
                            "How many cubic centimeters are enclosed by a {length} × {width} × {height} cm rectangular box?",
                            "Find the volume of a carton with length {length} cm, width {width} cm, and height {height} cm.",
                        )
                    ),
                    Call("calculate_box_volume"),
                    Assistant(("Volume: {result} cm³.",)),
                ),
            ),
            cases=size_cases,
        ),
        Task(
            id="longest",
            traces=(
                (
                    User(
                        (
                            "The parcel sides are {length}, {width}, and {height} cm. Does the longest side meet a {max_side} cm cap? Equality is allowed.",
                            "For the {length} × {width} × {height} cm parcel, check only the longest side against the inclusive {max_side} cm limit.",
                        )
                    ),
                    Call("check_longest_side_limit"),
                    Assistant(("Longest side: {result}.",)),
                ),
            ),
            cases=longest_cases,
        ),
        Task(
            id="padding",
            traces=(
                (
                    User(
                        (
                            "A {length} × {width} × {height} cm box needs {padding_cm} cm of padding on each face. What outside dimensions does that require?",
                            "Increase these box dimensions in order, {length} × {width} × {height} cm, to allow {padding_cm} cm of padding at both ends of each dimension.",
                        )
                    ),
                    Call("estimate_padding_allowance"),
                    Assistant(("Padded dimensions: {result} cm.",)),
                ),
            ),
            cases=padding_cases,
        ),
    ),
)


def resolve(length, width, height, max_length, max_width, max_height):
    fits = all(
        int(size) <= int(limit)
        for size, limit in zip(
            (length, width, height), (max_length, max_width, max_height)
        )
    )
    return f"The {length} × {width} × {height} cm parcel {'fits' if fits else 'does not fit'} the {max_length} × {max_width} × {max_height} cm limits without rotation."


SIMULATIONS = {
    "parcel_dimension_fit": (prepare, resolve),
    "calculate_package_girth": (prepare_girth, resolve_girth),
    "calculate_box_volume": (prepare, resolve_volume),
    "check_longest_side_limit": (prepare, resolve_longest),
    "estimate_padding_allowance": (prepare, resolve_padding),
}
