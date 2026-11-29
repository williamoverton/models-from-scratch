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
        previous = rng.randrange(0, 100000)
        current = previous + rng.randrange(1, 10000)
        yield {"previous": f"{previous / 10:.1f}", "current": f"{current / 10:.1f}"}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(previous, current):
    return f"{Decimal(current) - Decimal(previous):.1f}"


METER_UNITS = {"M-210": "kWh", "M-214": "Wh", "M-219": "MWh", "M-222": "kWh"}

RESET_DATES = {
    "R-117": ("2025-11-02", "2026-02-27"),
    "R-119": (),
    "R-123": ("2026-03-12",),
    "R-126": ("2025-08-30", "2025-12-01", "2026-04-04"),
}


def meter_conversion_cases(rng, count):
    for case in cases(rng, count):
        yield {"reading_kwh": case["current"]}


def meter_unit_cases(rng, count):
    for _ in range(count):
        yield {"meter_id": rng.choice(tuple(METER_UNITS))}


def meter_reset_cases(rng, count):
    for _ in range(count):
        yield {"meter_serial": rng.choice(tuple(RESET_DATES))}


def resolve_average_meter_register_values(previous, current):
    mean = (Decimal(previous) + Decimal(current)) / 2
    return f"{mean:.1f}" if mean == mean.quantize(Decimal("0.1")) else f"{mean:.2f}"


def resolve_read_meter_register_units(meter_id):
    return METER_UNITS[meter_id]


def resolve_convert_meter_index_to_mwh(reading_kwh):
    return format(Decimal(reading_kwh).scaleb(-3).normalize(), "f")


def resolve_describe_meter_reset_history(meter_serial):
    return ", ".join(RESET_DATES[meter_serial]) or "no recorded resets"


SCHEMA = Schema(
    id="energy_meter_usage_difference",
    tools=(
        Tool(
            id="energy_meter_usage_difference",
            names=(
                "calculate_meter_usage",
                "subtract_meter_readings",
                "compute_meter_consumption",
                "calculate_reading_difference",
                "derive_kwh_from_readings",
                "find_meter_usage",
                "compute_cumulative_usage",
                "calculate_kwh_difference",
                "subtract_previous_reading",
                "measure_usage_between_readings",
            ),
            descriptions=(
                "Subtract the previous meter reading from the current reading.",
                "Calculate consumption from two cumulative kWh readings.",
                "Compute current reading minus previous reading in kWh.",
                "Find electricity usage from earlier and later cumulative readings.",
                "Determine consumption by subtracting the earlier meter value.",
                "Calculate the difference between current and previous meter readings.",
                "Derive kWh used from a pair of cumulative readings.",
                "Subtract the prior reading from the latest reading.",
                "Compute meter consumption as the change in the reading.",
                "Find the kWh difference between two meter readings.",
            ),
            parameters=(
                Parameter(names=("previous", "previous_reading")),
                Parameter(names=("current", "current_reading")),
            ),
        ),
        Tool(
            id="read_meter_register_units",
            names=("read_meter_register_units",),
            descriptions=("Look up the unit shown on a meter's register.",),
            parameters=(Parameter(("meter_id",)),),
        ),
        Tool(
            id="convert_meter_index_to_mwh",
            names=("convert_meter_index_to_mwh",),
            descriptions=("Express a single cumulative meter index in MWh.",),
            parameters=(Parameter(("reading_kwh",)),),
        ),
        Tool(
            id="average_meter_register_values",
            names=("average_meter_register_values",),
            descriptions=("Return the mean of two cumulative register values.",),
            parameters=(
                Parameter(("previous",)),
                Parameter(("current",)),
            ),
        ),
        Tool(
            id="describe_meter_reset_history",
            names=("describe_meter_reset_history",),
            descriptions=("List recorded reset dates for a meter.",),
            parameters=(Parameter(("meter_serial",)),),
        ),
    ),
    tasks=(
        Task(
            id="difference",
            traces=(
                (
                    User(
                        (
                            "A cumulative electricity meter previously read {previous} kWh and now reads {current} kWh. How much was used?",
                            "Calculate kWh consumed between the earlier reading {previous} and later reading {current}; there was no reset.",
                            "The cumulative meter went from {previous} to {current} kWh without resetting. Find the electricity used.",
                            "How many kWh were consumed as the meter rose from {previous} to {current}, with no reset?",
                            "Subtract the previous cumulative reading of {previous} kWh from the current {current} kWh. What is usage?",
                            "Calculate electricity consumption from cumulative readings: previous {previous} kWh, current {current} kWh, no reset.",
                            "An electricity meter read {previous} kWh before and {current} kWh now. What is the usage difference?",
                            "Find the kWh used between a previous meter reading of {previous} and a current reading of {current}; the meter did not reset.",
                            "With cumulative meter readings of {previous} kWh earlier and {current} kWh now, how much electricity was used?",
                            "The current reading is {current} kWh and the prior reading was {previous} kWh. Calculate the consumption without a reset.",
                            "Determine meter usage in kWh given an earlier cumulative reading of {previous} and a later one of {current}.",
                            "A cumulative meter changed from {previous} to {current} kWh. Assuming no reset, calculate the consumption.",
                        )
                    ),
                    Call("energy_meter_usage_difference"),
                    Assistant(
                        ("Usage: {result} kWh.", "Consumption was {result} kWh.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="register_mean",
            traces=(
                (
                    User(
                        (
                            "The earlier register value was {previous} kWh and the later value was {current} kWh. Report their arithmetic mean, not the change.",
                            "Average the two cumulative register readings {previous} kWh and {current} kWh.",
                        )
                    ),
                    Call("average_meter_register_values"),
                    Assistant(("The mean register value is {result} kWh.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="register_unit",
            traces=(
                (
                    User(
                        (
                            "What unit is displayed on meter {meter_id} in the sample registry?",
                            "Look up the unit printed next to the register reading on sample meter {meter_id}.",
                        )
                    ),
                    Call("read_meter_register_units"),
                    Assistant(("The register displays {result}.",)),
                ),
            ),
            cases=meter_unit_cases,
        ),
        Task(
            id="index_mwh",
            traces=(
                (
                    User(
                        (
                            "Convert the cumulative register value {reading_kwh} kWh into megawatt-hours.",
                            "Express this single meter reading in MWh: {reading_kwh} kWh.",
                        )
                    ),
                    Call("convert_meter_index_to_mwh"),
                    Assistant(("The reading is {result} MWh.",)),
                ),
            ),
            cases=meter_conversion_cases,
        ),
        Task(
            id="reset_history",
            traces=(
                (
                    User(
                        (
                            "On what dates was meter {meter_serial} reset according to the sample maintenance log?",
                            "List recorded resets for sample meter serial {meter_serial}, or say if there were none.",
                        )
                    ),
                    Call("describe_meter_reset_history"),
                    Assistant(("Reset history: {result}.",)),
                ),
            ),
            cases=meter_reset_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_meter_usage_difference": (prepare, resolve),
    "average_meter_register_values": (prepare, resolve_average_meter_register_values),
    "read_meter_register_units": (direct_case, resolve_read_meter_register_units),
    "convert_meter_index_to_mwh": (direct_case, resolve_convert_meter_index_to_mwh),
    "describe_meter_reset_history": (direct_case, resolve_describe_meter_reset_history),
}
