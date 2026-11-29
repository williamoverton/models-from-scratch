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
        yield {"mbps": str(rng.randint(1, 10000)), "unit": rng.choice(("Kbps", "Gbps"))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(mbps, unit):
    value = Decimal(mbps) * (Decimal(1000) if unit == "Kbps" else Decimal("0.001"))
    return f"{value.normalize():f} {unit}"


BYTE_UNIT_EXPONENTS = {"KiB": 1, "MiB": 2, "GiB": 3}


def transfer_time_cases(rng, count):
    for _ in range(count):
        yield {
            "file_size_mb": str(rng.randint(20, 1600)),
            "mbps": str(rng.choice((24, 40, 80, 100, 120, 200, 400, 1000))),
        }


def resolve_transfer_time(file_size_mb, mbps):
    return f"{Decimal(file_size_mb) * 8 / Decimal(mbps):.2f}"


def byte_rate_cases(rng, count):
    for case in cases(rng, count):
        yield {"mbps": case["mbps"]}


def resolve_byte_rate(mbps):
    return f"{(Decimal(mbps) / 8).normalize():f}"


def storage_cases(rng, count):
    units = tuple(BYTE_UNIT_EXPONENTS)
    for _ in range(count):
        source, target = rng.sample(units, 2)
        quantity = rng.randint(1, 80) * 256
        yield {"quantity": str(quantity), "source_unit": source, "target_unit": target}


def resolve_storage(quantity, source_unit, target_unit):
    power = BYTE_UNIT_EXPONENTS[source_unit] - BYTE_UNIT_EXPONENTS[target_unit]
    value = Decimal(quantity) * Decimal(1024) ** power
    return f"{value.normalize():f} {target_unit}"


def link_share_cases(rng, count):
    for _ in range(count):
        rated = rng.choice((100, 200, 250, 500, 1000))
        yield {"measured_mbps": str(rng.randint(0, rated)), "rated_mbps": str(rated)}


def resolve_link_share(measured_mbps, rated_mbps):
    return f"{Decimal(measured_mbps) * 100 / Decimal(rated_mbps):.1f}%"


SCHEMA = Schema(
    id="network_bandwidth_units_conversion",
    tools=(
        Tool(
            id="network_bandwidth_units_conversion",
            names=(
                "convert_sample_bandwidth",
                "convert_bandwidth_units",
                "convert_mbps_rate",
                "convert_mbps_to_target_unit",
                "translate_decimal_bitrate",
                "calculate_bandwidth_conversion",
                "convert_network_bit_rate",
                "express_mbps_in_target_unit",
                "convert_decimal_bandwidth",
                "compute_mbps_unit_conversion",
            ),
            descriptions=(
                "Convert Mbps to decimal Kbps or Gbps.",
                "Convert network bit rates using decimal units.",
                "Express an Mbps rate in the requested Kbps or Gbps unit using decimal factors.",
                "Convert megabits per second to kilobits or gigabits per second.",
                "Convert Mbps to Kbps by multiplying by 1000 or to Gbps by dividing by 1000.",
                "Translate an Mbps bandwidth value to the selected decimal bit-rate unit.",
                "Calculate a decimal-unit conversion from Mbps to Kbps or Gbps.",
                "Return the given Mbps rate in the requested Kbps or Gbps unit.",
                "Change network bandwidth from Mbps to a supported decimal target unit.",
                "Compute the equivalent decimal Kbps or Gbps for a given Mbps rate.",
            ),
            parameters=(
                Parameter(names=("mbps", "rate_mbps")),
                Parameter(names=("unit", "target_unit")),
            ),
        ),
        Tool(
            id="convert_mbps_to_megabytes_per_second",
            names=("convert_mbps_to_megabytes_per_second",),
            descriptions=("Convert a bit rate in Mbps to a byte rate in MB/s.",),
            parameters=(Parameter(("mbps",)),),
        ),
        Tool(
            id="convert_binary_storage_units",
            names=("convert_binary_storage_units",),
            descriptions=("Convert a storage quantity between binary byte units.",),
            parameters=(
                Parameter(("quantity",)),
                Parameter(("source_unit",)),
                Parameter(("target_unit",)),
            ),
        ),
        Tool(
            id="estimate_transfer_seconds",
            names=("estimate_transfer_seconds",),
            descriptions=(
                "Estimate transfer duration from file size and a link rate.",
            ),
            parameters=(Parameter(("file_size_mb",)), Parameter(("mbps",))),
        ),
        Tool(
            id="calculate_link_utilization_percent",
            names=("calculate_link_utilization_percent",),
            descriptions=(
                "Report observed throughput as a percentage of rated link speed.",
            ),
            parameters=(Parameter(("measured_mbps",)), Parameter(("rated_mbps",))),
        ),
    ),
    tasks=(
        Task(
            id="convert",
            traces=(
                (
                    User(
                        (
                            "Convert {mbps} Mbps to {unit}. Use 1 Mbps = 1000 Kbps and 1000 Mbps = 1 Gbps.",
                            "Express {mbps} Mbps in {unit}, using decimal bit-rate units: 1 Mbps = 1000 Kbps and 1 Gbps = 1000 Mbps.",
                            "How many {unit} is {mbps} Mbps? Use decimal rates: 1 Mbps = 1000 Kbps and 1000 Mbps = 1 Gbps.",
                            "Translate {mbps} Mbps into {unit}; 1 Mbps equals 1000 Kbps and 1000 Mbps equals 1 Gbps.",
                            "Give the equivalent of {mbps} Mbps in {unit}, with 1 Mbps = 1000 Kbps and 1 Gbps = 1000 Mbps.",
                            "Using decimal bandwidth units, convert {mbps} Mbps to {unit}. There are 1000 Kbps per Mbps and 1000 Mbps per Gbps.",
                            "What is {mbps} Mbps expressed as {unit}? Assume 1 Mbps = 1000 Kbps and 1000 Mbps = 1 Gbps.",
                            "Please convert the rate {mbps} Mbps into {unit}, using 1000 Kbps per Mbps and 1000 Mbps per Gbps.",
                            "Calculate {mbps} Mbps in {unit}; use the decimal relationships 1 Mbps = 1000 Kbps and 1 Gbps = 1000 Mbps.",
                            "A connection runs at {mbps} Mbps. Express that in {unit}, with 1 Mbps = 1000 Kbps and 1000 Mbps = 1 Gbps.",
                            "Change {mbps} Mbps to {unit}, treating 1000 Kbps as 1 Mbps and 1000 Mbps as 1 Gbps.",
                            "Find the {unit} equivalent of {mbps} Mbps using decimal factors: 1 Mbps = 1000 Kbps, 1000 Mbps = 1 Gbps.",
                        )
                    ),
                    Call("network_bandwidth_units_conversion"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="transfer_time",
            traces=(
                (
                    User(
                        (
                            "How many seconds does a {file_size_mb} MB file take over a steady {mbps} Mbps link? Use decimal units, ignore overhead, and round to two places.",
                            "Assuming decimal MB and Mbps, estimate the seconds to move {file_size_mb} MB at {mbps} Mbps. Ignore overhead and give two decimals.",
                        )
                    ),
                    Call("estimate_transfer_seconds"),
                    Assistant(
                        (
                            "Estimated transfer time: {result} seconds.",
                            "The transfer would take {result} seconds.",
                        )
                    ),
                ),
            ),
            cases=transfer_time_cases,
        ),
        Task(
            id="byte_rate",
            traces=(
                (
                    User(
                        (
                            "A link is rated for {mbps} megabits per second. Express that rate in decimal megabytes per second.",
                            "At {mbps} Mbps, what is the equivalent throughput in MB/s, not a bit rate?",
                        )
                    ),
                    Call("convert_mbps_to_megabytes_per_second"),
                    Assistant(
                        (
                            "The byte rate is {result} MB/s.",
                            "Equivalent throughput: {result} MB/s.",
                        )
                    ),
                ),
            ),
            cases=byte_rate_cases,
        ),
        Task(
            id="storage",
            traces=(
                (
                    User(
                        (
                            "A cache occupies {quantity} {source_unit}. Convert that amount to {target_unit}, using binary units.",
                            "Express {quantity} {source_unit} in {target_unit}. Use powers of 1024 for this storage quantity.",
                        )
                    ),
                    Call("convert_binary_storage_units"),
                    Assistant(
                        (
                            "Equivalent storage quantity: {result}.",
                            "The cache occupies {result}.",
                        )
                    ),
                ),
            ),
            cases=storage_cases,
        ),
        Task(
            id="link_share",
            traces=(
                (
                    User(
                        (
                            "Measured throughput is {measured_mbps} Mbps on a {rated_mbps} Mbps link. What percentage of rated speed is being used, to one decimal?",
                            "Express {measured_mbps} Mbps as a share of the rated {rated_mbps} Mbps. Give a percentage to one decimal place.",
                        )
                    ),
                    Call("calculate_link_utilization_percent"),
                    Assistant(
                        (
                            "Link utilization: {result}.",
                            "The link is operating at {result} of rated speed.",
                        )
                    ),
                ),
            ),
            cases=link_share_cases,
        ),
    ),
)


SIMULATIONS = {
    "network_bandwidth_units_conversion": (prepare, resolve),
    "estimate_transfer_seconds": (direct_case, resolve_transfer_time),
    "convert_mbps_to_megabytes_per_second": (direct_case, resolve_byte_rate),
    "convert_binary_storage_units": (direct_case, resolve_storage),
    "calculate_link_utilization_percent": (direct_case, resolve_link_share),
}
