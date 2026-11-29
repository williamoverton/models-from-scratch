from datetime import date, timedelta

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
    devices = ("heater", "fan", "washer", "dryer", "fridge", "oven", "pump")
    for _ in range(count):
        rows = list(zip(rng.sample(devices, 3), rng.sample(range(1, 101), 3)))
        yield {
            "rows": rows,
            "options": "; ".join(f"{device}: {usage} kWh" for device, usage in rows),
        }


def prepare(*, task_id, case):
    device, _ = min(case["rows"], key=lambda row: row[1])
    return Decision(fields=case, arguments={"device": device})


def resolve(device):
    return f"Selected device: {device}."


EFFICIENCY_LABELS = {
    "Alto A-4": "A",
    "Brisk B-7": "C",
    "Cobalt C-2": "B",
    "Drift D-6": "D",
}
STANDBY_WATTS = {"heater": "0.4", "washer": "0.8", "dryer": "1.2", "oven": "2.0"}


def usage_spread_cases(rng, count):
    for case in cases(rng, count):
        yield {"readings": case["options"]}


def efficiency_cases(rng, count):
    for _ in range(count):
        yield {"model": rng.choice(tuple(EFFICIENCY_LABELS))}


def standby_cases(rng, count):
    for _ in range(count):
        yield {"device": rng.choice(tuple(STANDBY_WATTS))}


def usage_period_cases(rng, count):
    for _ in range(count):
        start = date(2026, 1, 1) + timedelta(days=rng.randrange(300))
        end = start + timedelta(days=rng.randint(1, 30))
        yield {
            "device": rng.choice(tuple(STANDBY_WATTS)),
            "start": start.isoformat(),
            "end": end.isoformat(),
        }


def resolve_compute_device_usage_spread(readings):
    values = [int(row.split(":", 1)[1].split()[0]) for row in readings.split(";")]
    return str(max(values) - min(values))


def resolve_read_device_efficiency_label(model):
    return EFFICIENCY_LABELS[model]


def resolve_read_device_standby_power(device):
    return STANDBY_WATTS[device]


def resolve_label_device_usage_period(device, start, end):
    return f"{device.capitalize()} usage: {start} through {end} (inclusive)"


SCHEMA = Schema(
    id="energy_lowest_device_usage",
    tools=(
        Tool(
            id="energy_lowest_device_usage",
            names=(
                "select_lowest_usage_device",
                "choose_least_consuming_device",
                "record_selected_device",
                "confirm_device_choice",
                "select_energy_device",
                "acknowledge_device_selection",
                "record_appliance_choice",
                "choose_device_by_name",
                "report_selected_device",
                "confirm_appliance_identifier",
            ),
            descriptions=(
                "Select a device by its identifier.",
                "Record the selected device.",
                "Confirm the supplied device choice.",
                "Acknowledge the named appliance selection.",
                "Record the device chosen for its usage.",
                "Select the supplied appliance identifier.",
                "Report the selected energy device.",
                "Confirm which device was chosen.",
                "Record the provided device name.",
                "Acknowledge a device choice.",
            ),
            parameters=(Parameter(names=("device", "appliance")),),
        ),
        Tool(
            id="read_device_efficiency_label",
            names=("read_device_efficiency_label",),
            descriptions=("Read the efficiency class of a device model.",),
            parameters=(Parameter(("model",)),),
        ),
        Tool(
            id="compute_device_usage_spread",
            names=("compute_device_usage_spread",),
            descriptions=(
                "Return the kWh gap between the highest and lowest readings.",
            ),
            parameters=(Parameter(("readings",)),),
        ),
        Tool(
            id="read_device_standby_power",
            names=("read_device_standby_power",),
            descriptions=("Look up standby wattage for one device.",),
            parameters=(Parameter(("device",)),),
        ),
        Tool(
            id="label_device_usage_period",
            names=("label_device_usage_period",),
            descriptions=("Format the recording interval for a device reading.",),
            parameters=(
                Parameter(("device",)),
                Parameter(("start",)),
                Parameter(("end",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="lowest",
            traces=(
                (
                    User(
                        (
                            "Select the device with the lowest electricity usage: {options}.",
                            "Choose the device that used the fewest kWh: {options}.",
                            "Which device consumed the least electricity? {options}.",
                            "From {options}, select the appliance with the smallest kWh usage.",
                            "Pick the lowest-usage device from these electricity readings: {options}.",
                            "Compare the devices' kWh usage and choose the least consuming one: {options}.",
                            "Identify the device with minimum electricity consumption among {options}.",
                            "Device usage is {options}. Select the one using the fewest kWh.",
                            "Which of these devices used the least energy? {options}.",
                            "Choose the appliance with the lowest listed electricity use: {options}.",
                            "Find the smallest kWh reading and select its device: {options}.",
                            "Select the least electricity-consuming device using these values: {options}.",
                        )
                    ),
                    Call("energy_lowest_device_usage"),
                    Assistant(("{result}", "Choice recorded. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="usage_spread",
            traces=(
                (
                    User(
                        (
                            "The devices recorded {readings}. What is the gap between the highest and lowest readings?",
                            "Find the range in kWh across these device readings: {readings}.",
                        )
                    ),
                    Call("compute_device_usage_spread"),
                    Assistant(("The spread is {result} kWh.",)),
                ),
            ),
            cases=usage_spread_cases,
        ),
        Task(
            id="efficiency_label",
            traces=(
                (
                    User(
                        (
                            "What energy-efficiency class does model {model} carry in the sample catalog?",
                            "Find the letter on the sample energy-efficiency label for {model}.",
                        )
                    ),
                    Call("read_device_efficiency_label"),
                    Assistant(("The listed efficiency class is {result}.",)),
                ),
            ),
            cases=efficiency_cases,
        ),
        Task(
            id="standby_power",
            traces=(
                (
                    User(
                        (
                            "How many watts does the {device} draw on standby according to the sample equipment log?",
                            "Read the idle standby power rating for the {device} from the sample equipment log.",
                        )
                    ),
                    Call("read_device_standby_power"),
                    Assistant(("The recorded standby draw is {result} W.",)),
                ),
            ),
            cases=standby_cases,
        ),
        Task(
            id="usage_period",
            traces=(
                (
                    User(
                        (
                            "Write a label for the {device} usage report covering {start} through {end}, inclusive.",
                            "Turn the {device} recording dates {start} and {end} into a one-line report label with both endpoints.",
                        )
                    ),
                    Call("label_device_usage_period"),
                    Assistant(("Report label: {result}.",)),
                ),
            ),
            cases=usage_period_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_lowest_device_usage": (prepare, resolve),
    "compute_device_usage_spread": (direct_case, resolve_compute_device_usage_spread),
    "read_device_efficiency_label": (direct_case, resolve_read_device_efficiency_label),
    "read_device_standby_power": (direct_case, resolve_read_device_standby_power),
    "label_device_usage_period": (direct_case, resolve_label_device_usage_period),
}
