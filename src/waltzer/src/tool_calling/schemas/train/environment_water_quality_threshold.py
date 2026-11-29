from decimal import Decimal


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
        threshold = rng.randint(5, 30)
        yield {
            "reading": max(0, threshold + rng.randint(-5, 5)),
            "threshold": threshold,
        }


def prepare(*, task_id, case):
    return Decision(
        fields=case, arguments={key: str(value) for key, value in case.items()}
    )


def resolve(reading, threshold):
    return "above threshold" if int(reading) > int(threshold) else "not above threshold"


_DETECTION_LIMITS = {
    ("chloride", "ion chromatography"): "0.10 mg/L",
    ("sulfate", "ion chromatography"): "0.15 mg/L",
    ("chloride", "titration"): "1.00 mg/L",
    ("calcium", "titration"): "0.50 mg/L",
}


def _conversion_cases(rng, count):
    for _ in range(count):
        yield {"reading": f"{rng.randint(0, 3000) / 100:.2f}"}


def _detection_cases(rng, count):
    for _ in range(count):
        analyte, method = rng.choice(tuple(_DETECTION_LIMITS))
        yield {"analyte": analyte, "method": method}


def _formatting_cases(rng, count):
    for case in _conversion_cases(rng, count):
        yield {**case, "unit": rng.choice(("mg/L", "µg/L", "mmol/L"))}


def _calculate_absolute_threshold_gap(reading, threshold):
    return f"{abs(int(reading) - int(threshold))} mg/L"


def _convert_sample_concentration(reading):
    return f"{Decimal(reading) * 1000:.0f} µg/L"


def _lookup_sample_detection_limit(analyte, method):
    return _DETECTION_LIMITS[analyte, method]


def _format_water_sample_result(reading, unit):
    return f"{reading} {unit}"


SCHEMA = Schema(
    id="environment_water_quality_threshold",
    tools=(
        Tool(
            id="environment_water_quality_threshold",
            names=(
                "compare_water_reading",
                "check_reading_threshold",
                "check_water_measurement_limit",
                "compare_sample_to_threshold",
                "test_water_reading_above",
                "evaluate_water_threshold",
                "check_sample_reading",
                "assess_measurement_against_limit",
                "compare_water_quality_value",
                "determine_reading_above_threshold",
            ),
            descriptions=(
                "Compare a water measurement with the supplied threshold.",
                "Report whether a reading strictly exceeds a threshold.",
                "Check if the water reading is greater than the supplied limit; equality is not above.",
                "Compare the sample measurement against its threshold using strict greater-than.",
                "Determine whether a reading exceeds, rather than equals, the threshold.",
                "Classify the water measurement as above or not above the limit.",
                "Test a water reading against a threshold, treating equality as not above.",
                "Report above threshold only when the reading is greater than the limit.",
                "Evaluate whether the supplied measurement strictly exceeds its threshold.",
                "Compare the water sample reading with the provided cutoff.",
            ),
            parameters=(
                Parameter(names=("reading", "measurement")),
                Parameter(names=("threshold", "limit")),
            ),
        ),
        Tool(
            id="convert_sample_concentration",
            names=("convert_sample_concentration",),
            descriptions=(
                "Convert a concentration from mg/L to micrograms per litre.",
            ),
            parameters=(Parameter(("reading",)),),
        ),
        Tool(
            id="lookup_sample_detection_limit",
            names=("lookup_sample_detection_limit",),
            descriptions=("Read the laboratory detection limit for an analyte.",),
            parameters=(
                Parameter(("analyte",)),
                Parameter(("method",)),
            ),
        ),
        Tool(
            id="calculate_absolute_threshold_gap",
            names=("calculate_absolute_threshold_gap",),
            descriptions=(
                "Return the unsigned distance between reading and threshold.",
            ),
            parameters=(
                Parameter(("reading",)),
                Parameter(("threshold",)),
            ),
        ),
        Tool(
            id="format_water_sample_result",
            names=("format_water_sample_result",),
            descriptions=("Format a sample's concentration and measurement unit.",),
            parameters=(
                Parameter(("reading",)),
                Parameter(("unit",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="compare",
            traces=(
                (
                    User(
                        (
                            "A water sample reading is {reading} mg/L; the comparison threshold is {threshold} mg/L. Is the reading strictly above the threshold?",
                            "Compare {reading} mg/L with {threshold} mg/L. Report above threshold only if the reading is greater; equality is not above.",
                            "Is the water reading of {reading} mg/L greater than the {threshold} mg/L threshold? Equality does not count as above.",
                            "Classify a water sample at {reading} mg/L against {threshold} mg/L: above only means strictly greater.",
                            "The threshold is {threshold} mg/L and the reading is {reading} mg/L. Is it strictly above?",
                            "Check whether {reading} mg/L exceeds {threshold} mg/L, treating equality as not above.",
                            "A sample measured {reading} mg/L against a {threshold} mg/L cutoff. Report whether it is above; equal is not above.",
                            "Does the water measurement {reading} mg/L strictly exceed its {threshold} mg/L threshold?",
                            "Compare the water reading {reading} mg/L to the limit {threshold} mg/L. Only a greater reading is above.",
                            "Is {reading} mg/L above {threshold} mg/L? Use a strict comparison, so equal values are not above.",
                            "Evaluate a {reading} mg/L sample with a threshold of {threshold} mg/L; above requires a strictly higher reading.",
                            "For a water reading of {reading} mg/L and threshold of {threshold} mg/L, say whether the reading is strictly above.",
                        )
                    ),
                    Call("environment_water_quality_threshold"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_absolute_threshold_gap",
            traces=(
                (
                    User(
                        (
                            "A water reading is {reading} mg/L and its comparison threshold is {threshold} mg/L. What is the absolute difference?",
                            "How far apart are the sample value of {reading} mg/L and the reference value of {threshold} mg/L? Give an unsigned gap.",
                        )
                    ),
                    Call("calculate_absolute_threshold_gap"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="convert_sample_concentration",
            traces=(
                (
                    User(
                        (
                            "A water test reports {reading} mg/L. How many micrograms per litre is that?",
                            "Express this concentration of {reading} milligrams per litre in µg/L.",
                        )
                    ),
                    Call("convert_sample_concentration"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_conversion_cases,
        ),
        Task(
            id="lookup_sample_detection_limit",
            traces=(
                (
                    User(
                        (
                            "According to the sample lab table, what is the smallest detectable concentration of {analyte} by {method}?",
                            "Give the sample lab sensitivity cutoff for {analyte} with the {method} method.",
                        )
                    ),
                    Call("lookup_sample_detection_limit"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_detection_cases,
        ),
        Task(
            id="format_water_sample_result",
            traces=(
                (
                    User(
                        (
                            "Write a water test result as one value with its unit: value {reading}, units {unit}. Do not convert.",
                            "Combine the sample measurement {reading} and the unit {unit} on one line, with a space.",
                        )
                    ),
                    Call("format_water_sample_result"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_formatting_cases,
        ),
    ),
)


SIMULATIONS = {
    "environment_water_quality_threshold": (prepare, resolve),
    "calculate_absolute_threshold_gap": (prepare, _calculate_absolute_threshold_gap),
    "convert_sample_concentration": (direct_case, _convert_sample_concentration),
    "lookup_sample_detection_limit": (direct_case, _lookup_sample_detection_limit),
    "format_water_sample_result": (direct_case, _format_water_sample_result),
}
