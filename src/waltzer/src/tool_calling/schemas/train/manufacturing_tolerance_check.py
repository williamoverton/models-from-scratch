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
        nominal = rng.randint(20, 80)
        tolerance = rng.randint(2, 5)
        offset = rng.randint(-tolerance - 3, tolerance + 3)
        yield {
            "nominal": str(nominal),
            "tolerance": str(tolerance),
            "measurement": str(nominal + offset),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(nominal, tolerance, measurement):
    return (
        "within tolerance"
        if abs(int(measurement) - int(nominal)) <= int(tolerance)
        else "outside tolerance"
    )


GAUGE_INCREMENTS = {"G-12": "0.1", "G-24": "0.02", "G-31": "0.05", "G-42": "0.01"}


def deviation_cases(rng, count):
    for case in cases(rng, count):
        yield {"measurement_mm": case["measurement"], "nominal_mm": case["nominal"]}


def resolve_deviation(measurement_mm, nominal_mm):
    return f"{int(measurement_mm) - int(nominal_mm):+d}"


def band_width_cases(rng, count):
    for _ in range(count):
        yield {"tolerance_mm": str(rng.randint(1, 20))}


def resolve_band_width(tolerance_mm):
    return str(2 * int(tolerance_mm))


def resolution_cases(rng, count):
    for _ in range(count):
        yield {"gauge_model": rng.choice(tuple(GAUGE_INCREMENTS))}


def resolve_resolution(gauge_model):
    return GAUGE_INCREMENTS[gauge_model]


def upper_clearance_cases(rng, count):
    for case in cases(rng, count):
        yield {
            "measurement_mm": case["measurement"],
            "nominal_mm": case["nominal"],
            "tolerance_mm": case["tolerance"],
        }


def resolve_upper_clearance(measurement_mm, nominal_mm, tolerance_mm):
    return f"{int(nominal_mm) + int(tolerance_mm) - int(measurement_mm):+d}"


SCHEMA = Schema(
    id="manufacturing_tolerance_check",
    tools=(
        Tool(
            id="manufacturing_tolerance_check",
            names=(
                "check_measurement_tolerance",
                "evaluate_part_tolerance",
                "assess_measurement_tolerance",
                "classify_part_measurement",
                "compare_measurement_to_tolerance",
                "determine_tolerance_status",
                "evaluate_measurement_limits",
                "check_part_size_tolerance",
                "calculate_tolerance_conformance",
                "assess_nominal_deviation",
            ),
            descriptions=(
                "Check a measurement against a nominal value and symmetric inclusive tolerance.",
                "Determine whether the measurement lies within the inclusive tolerance.",
                "Classify a measured size relative to nominal plus or minus the allowed deviation.",
                "Assess whether the absolute deviation from nominal is within tolerance, including both limits.",
                "Compare a part measurement with the inclusive symmetric tolerance interval.",
                "Return whether the measurement is within or outside the nominal tolerance.",
                "Evaluate a measurement against its nominal value and allowed deviation.",
                "Check if a measured dimension meets inclusive upper and lower tolerance bounds.",
                "Determine tolerance conformance using the absolute difference from nominal.",
                "Assess a part size against a symmetric tolerance around its nominal size.",
            ),
            parameters=(
                Parameter(names=("nominal", "nominal_size")),
                Parameter(names=("tolerance", "allowed_deviation")),
                Parameter(names=("measurement", "measured_size")),
            ),
        ),
        Tool(
            id="calculate_signed_size_deviation",
            names=("calculate_signed_size_deviation",),
            descriptions=("Return measured size minus nominal size in millimeters.",),
            parameters=(Parameter(("measurement_mm",)), Parameter(("nominal_mm",))),
        ),
        Tool(
            id="find_tolerance_band_width",
            names=("find_tolerance_band_width",),
            descriptions=("Return the full width of a symmetric tolerance band.",),
            parameters=(Parameter(("tolerance_mm",)),),
        ),
        Tool(
            id="read_gauge_resolution",
            names=("read_gauge_resolution",),
            descriptions=(
                "Retrieve the smallest reading increment for a gauge model.",
            ),
            parameters=(Parameter(("gauge_model",)),),
        ),
        Tool(
            id="calculate_upper_tolerance_clearance",
            names=("calculate_upper_tolerance_clearance",),
            descriptions=(
                "Return the signed distance from a measurement to the upper tolerance limit in millimeters.",
            ),
            parameters=(
                Parameter(("measurement_mm",)),
                Parameter(("nominal_mm",)),
                Parameter(("tolerance_mm",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="tolerance",
            traces=(
                (
                    User(
                        (
                            "Nominal size is {nominal} mm with tolerance ±{tolerance} mm, inclusive. Is a measurement of {measurement} mm within tolerance?",
                            "Check {measurement} mm against {nominal} ± {tolerance} mm. Both limits pass.",
                            "Does {measurement} mm meet a nominal size of {nominal} mm with an inclusive ±{tolerance} mm tolerance?",
                            "Classify a {measurement} mm measurement against {nominal} mm plus or minus {tolerance} mm, including the endpoints.",
                            "A part measures {measurement} mm; its nominal size is {nominal} mm and tolerance is ±{tolerance} mm. Are the inclusive limits met?",
                            "Is {measurement} mm within the inclusive range defined by {nominal} ± {tolerance} mm?",
                            "Check whether a measured {measurement} mm is within {tolerance} mm of the nominal {nominal} mm; equality is acceptable.",
                            "For a nominal {nominal} mm and symmetric tolerance of {tolerance} mm, assess the {measurement} mm measurement, counting either limit as passing.",
                            "Determine whether {measurement} mm is inside or outside the {nominal} ± {tolerance} mm tolerance, with both boundaries included.",
                            "The target is {nominal} mm, with an allowed deviation of {tolerance} mm inclusive. Does {measurement} mm pass?",
                            "Evaluate {measurement} mm against a {nominal} mm nominal dimension and inclusive ±{tolerance} mm tolerance.",
                            "Is the deviation of {measurement} mm from {nominal} mm no greater than the allowed {tolerance} mm?",
                        )
                    ),
                    Call("manufacturing_tolerance_check"),
                    Assistant(("The measurement is {result}.", "Result: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="deviation",
            traces=(
                (
                    User(
                        (
                            "Measured size is {measurement_mm} mm and nominal is {nominal_mm} mm. What is the signed deviation, negative below nominal?",
                            "By how many signed millimeters does {measurement_mm} mm differ from the {nominal_mm} mm target? Use measured minus nominal.",
                        )
                    ),
                    Call("calculate_signed_size_deviation"),
                    Assistant(
                        (
                            "Signed deviation: {result} mm.",
                            "The measurement differs from nominal by {result} mm.",
                        )
                    ),
                ),
            ),
            cases=deviation_cases,
        ),
        Task(
            id="band_width",
            traces=(
                (
                    User(
                        (
                            "The drawing allows ±{tolerance_mm} mm around nominal. What is the full width of the allowable band?",
                            "What distance separates the lower and upper limits when tolerance is {tolerance_mm} mm on each side?",
                        )
                    ),
                    Call("find_tolerance_band_width"),
                    Assistant(
                        (
                            "Full band width: {result} mm.",
                            "The bounds are {result} mm apart.",
                        )
                    ),
                ),
            ),
            cases=band_width_cases,
        ),
        Task(
            id="resolution",
            traces=(
                (
                    User(
                        (
                            "What smallest reading increment is specified for gauge model {gauge_model}?",
                            "For the sample gauge {gauge_model}, tell me the resolution, not the part tolerance.",
                        )
                    ),
                    Call("read_gauge_resolution"),
                    Assistant(
                        (
                            "Gauge resolution: {result} mm.",
                            "The smallest increment is {result} mm.",
                        )
                    ),
                ),
            ),
            cases=resolution_cases,
        ),
        Task(
            id="upper_clearance",
            traces=(
                (
                    User(
                        (
                            "The target is {nominal_mm} mm with ±{tolerance_mm} mm allowed. At {measurement_mm} mm measured, what is the signed clearance to the upper limit? A value above it should be negative.",
                            "Use the ceiling of {nominal_mm} + {tolerance_mm} mm. Subtract the {measurement_mm} mm reading to find the signed headroom.",
                        )
                    ),
                    Call("calculate_upper_tolerance_clearance"),
                    Assistant(
                        (
                            "Headroom to the upper limit: {result} mm.",
                            "The signed upper clearance is {result} mm.",
                        )
                    ),
                ),
            ),
            cases=upper_clearance_cases,
        ),
    ),
)


SIMULATIONS = {
    "manufacturing_tolerance_check": (prepare, resolve),
    "calculate_signed_size_deviation": (direct_case, resolve_deviation),
    "find_tolerance_band_width": (direct_case, resolve_band_width),
    "read_gauge_resolution": (direct_case, resolve_resolution),
    "calculate_upper_tolerance_clearance": (direct_case, resolve_upper_clearance),
}
