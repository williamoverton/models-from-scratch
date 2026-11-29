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
        yield {"hours": str(rng.randrange(1, 25)), "watts": str(rng.randrange(1, 3001))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


MODEL_VOLTAGES = {
    "Kettle K-12": 120,
    "Oven O-24": 240,
    "Fan F-23": 230,
    "Lamp L-12": 120,
}


def power_conversion_cases(rng, count):
    for case in cases(rng, count):
        yield {"watts": case["watts"]}


def runtime_cases(rng, count):
    for _ in range(count):
        yield {"hours": f"{rng.randrange(1, 97) / 4:g}"}


def voltage_cases(rng, count):
    for _ in range(count):
        yield {"model": rng.choice(tuple(MODEL_VOLTAGES))}


def circuit_share_cases(rng, count):
    for _ in range(count):
        circuit_watts = rng.choice((1200, 1800, 2400, 3000))
        yield {
            "circuit_watts": str(circuit_watts),
            "watts": str(rng.randrange(1, circuit_watts + 1)),
        }


def resolve_convert_appliance_power_to_kw(watts):
    return format(Decimal(watts).scaleb(-3).normalize(), "f")


def resolve_convert_runtime_to_minutes(hours):
    return format((Decimal(hours) * 60).normalize(), "f")


def resolve_lookup_appliance_voltage(model):
    return str(MODEL_VOLTAGES[model])


def resolve_estimate_power_circuit_share(watts, circuit_watts):
    return f"{Decimal(watts) * 100 / Decimal(circuit_watts):.1f}"


SCHEMA = Schema(
    id="energy_use",
    tools=(
        Tool(
            id="energy_use",
            names=(
                "energy_use",
                "calculate_kwh",
                "compute_energy_consumption",
                "appliance_energy_use",
                "watts_hours_to_kwh",
                "calculate_appliance_kwh",
                "get_energy_consumption",
                "compute_kilowatt_hours",
                "power_duration_to_kwh",
                "calculate_electricity_use",
            ),
            descriptions=(
                "Calculate kilowatt-hours from appliance watts and hours of use.",
                "Find energy consumption in kWh for a power rating and duration.",
                "Compute appliance energy in kWh from watts and hours.",
                "Convert a power rating in watts and duration in hours to kilowatt-hours.",
                "Calculate electricity consumption from watts multiplied by hours, in kWh.",
                "Return the energy used in kilowatt-hours for a wattage and duration.",
                "Find the kWh consumed by an appliance at the given watts over the given hours.",
                "Compute kilowatt-hours for a specified power in watts and time in hours.",
                "Determine energy usage in kWh from the supplied wattage and operating hours.",
                "Get energy consumption in kilowatt-hours for the given hours and watts.",
            ),
            parameters=(
                Parameter(names=("hours", "duration_hours")),
                Parameter(names=("watts", "power_watts")),
            ),
        ),
        Tool(
            id="convert_appliance_power_to_kw",
            names=("convert_appliance_power_to_kw",),
            descriptions=("Convert an appliance's power rating to kilowatts.",),
            parameters=(Parameter(("watts",)),),
        ),
        Tool(
            id="convert_runtime_to_minutes",
            names=("convert_runtime_to_minutes",),
            descriptions=("Express appliance runtime in minutes.",),
            parameters=(Parameter(("hours",)),),
        ),
        Tool(
            id="lookup_appliance_voltage",
            names=("lookup_appliance_voltage",),
            descriptions=("Look up the rated voltage of an appliance model.",),
            parameters=(Parameter(("model",)),),
        ),
        Tool(
            id="estimate_power_circuit_share",
            names=("estimate_power_circuit_share",),
            descriptions=("Express power draw as a percentage of circuit capacity.",),
            parameters=(
                Parameter(("watts",)),
                Parameter(("circuit_watts",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="consumption",
            traces=(
                (
                    User(
                        (
                            "How many kWh does a {watts} watt appliance use in {hours} hours?",
                            "Calculate energy for {hours} hours at {watts} watts.",
                            "Compute the kWh consumed by a {watts}-watt appliance running for {hours} hours.",
                            "An appliance draws {watts} watts for {hours} hours; give its energy use in kWh.",
                            "Convert {hours} hours at {watts} watts into kilowatt-hours.",
                            "What energy in kWh results from running {watts} watts for {hours} hours?",
                            "Find the electricity consumption in kWh for {watts} watts over {hours} hours.",
                            "For {hours} hours of operation at {watts} watts, determine kWh used.",
                            "Express in kilowatt-hours the energy of a {watts}-watt device used for {hours} hours.",
                            "A device operates {hours} hours at {watts} watts. How many kWh is that?",
                            "Work out kWh for an appliance rated {watts} watts and used for {hours} hours.",
                            "Calculate kilowatt-hours given power of {watts} watts and runtime of {hours} hours.",
                        )
                    ),
                    Call("energy_use"),
                    Assistant(
                        (
                            "It uses {result} kWh.",
                            "The energy consumption is {result} kWh.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="power_kw",
            traces=(
                (
                    User(
                        (
                            "The appliance nameplate says {watts} W. Express that power rating in kW.",
                            "Convert a rated power of {watts} watts into kilowatts, not kilowatt-hours.",
                        )
                    ),
                    Call("convert_appliance_power_to_kw"),
                    Assistant(("The power rating is {result} kW.",)),
                ),
            ),
            cases=power_conversion_cases,
        ),
        Task(
            id="runtime_minutes",
            traces=(
                (
                    User(
                        (
                            "The appliance ran for {hours} hours. How many minutes is that?",
                            "Express an operating time of {hours} hours in minutes.",
                        )
                    ),
                    Call("convert_runtime_to_minutes"),
                    Assistant(("The runtime was {result} minutes.",)),
                ),
            ),
            cases=runtime_cases,
        ),
        Task(
            id="rated_voltage",
            traces=(
                (
                    User(
                        (
                            "What voltage is listed for model {model} in the sample appliance catalog?",
                            "Read the nameplate voltage for {model} from the sample equipment catalog.",
                        )
                    ),
                    Call("lookup_appliance_voltage"),
                    Assistant(("The catalog rating is {result} V.",)),
                ),
            ),
            cases=voltage_cases,
        ),
        Task(
            id="circuit_share",
            traces=(
                (
                    User(
                        (
                            "A worksheet lists a {watts} W load and a {circuit_watts} W circuit capacity. What percent of the stated capacity is that, to one decimal place?",
                            "Compare {watts} W with the worksheet capacity of {circuit_watts} W; express the ratio as a percentage to one decimal place.",
                        )
                    ),
                    Call("estimate_power_circuit_share"),
                    Assistant(
                        ("The load represents {result}% of the stated capacity.",)
                    ),
                ),
            ),
            cases=circuit_share_cases,
        ),
    ),
)


def resolve(hours, watts):
    watt_hours = int(hours) * int(watts)
    return f"{watt_hours // 1000}.{watt_hours % 1000:03d}"


SIMULATIONS = {
    "energy_use": (prepare, resolve),
    "convert_appliance_power_to_kw": (
        direct_case,
        resolve_convert_appliance_power_to_kw,
    ),
    "convert_runtime_to_minutes": (direct_case, resolve_convert_runtime_to_minutes),
    "lookup_appliance_voltage": (direct_case, resolve_lookup_appliance_voltage),
    "estimate_power_circuit_share": (direct_case, resolve_estimate_power_circuit_share),
}
