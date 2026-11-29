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
    appliances = ("heater", "fan", "washer", "dryer", "fridge", "oven", "pump")
    for _ in range(count):
        names = rng.sample(appliances, 3)
        costs = rng.sample(range(100, 10001), 3)
        rows = list(zip(names, costs))
        yield {
            "rows": rows,
            "options": "; ".join(
                f"{name}: ${cost // 100}.{cost % 100:02d}" for name, cost in rows
            ),
        }


def prepare(*, task_id, case):
    appliance, _ = max(case["rows"], key=lambda row: row[1])
    return Decision(fields=case, arguments={"appliance": appliance})


def resolve(appliance):
    return f"Flagged appliance: {appliance}."


SERVICE_FEES = {
    "heater": "65.00",
    "fan": "25.00",
    "washer": "89.00",
    "fridge": "119.00",
}

BILLING_NOTES = {
    ("heater", "January"): "The heater operated only during the first week.",
    ("heater", "February"): "The reading covers a full month of operation.",
    ("fridge", "January"): "The door seal was replaced mid-month.",
    ("fan", "March"): "The fan was moved to the workshop circuit.",
}


def sum_cost_cases(rng, count):
    for case in cases(rng, count):
        yield {"options": case["options"]}


def service_fee_cases(rng, count):
    for _ in range(count):
        yield {"appliance_type": rng.choice(tuple(SERVICE_FEES))}


def cost_share_cases(rng, count):
    for _ in range(count):
        cents = rng.randint(1000, 10000)
        part = rng.randint(100, cents)
        yield {
            "appliance_cost": f"{part // 100}.{part % 100:02d}",
            "total_cost": f"{cents // 100}.{cents % 100:02d}",
        }


def billing_note_cases(rng, count):
    for _ in range(count):
        appliance, period = rng.choice(tuple(BILLING_NOTES))
        yield {"appliance": appliance, "period": period}


def resolve_sum_appliance_costs(options):
    total = sum(Decimal(entry.split(": $", 1)[1]) for entry in options.split("; "))
    return f"{total:.2f}"


def resolve_get_appliance_service_cost(appliance_type):
    return SERVICE_FEES[appliance_type]


def resolve_compute_appliance_cost_share(appliance_cost, total_cost):
    return f"{Decimal(appliance_cost) * 100 / Decimal(total_cost):.1f}"


def resolve_read_appliance_cost_note(appliance, period):
    return BILLING_NOTES[(appliance, period)]


SCHEMA = Schema(
    id="energy_largest_appliance_cost",
    tools=(
        Tool(
            id="energy_largest_appliance_cost",
            names=(
                "flag_highest_cost_appliance",
                "mark_costliest_device",
                "record_costly_appliance",
                "flag_selected_appliance",
                "mark_selected_device",
                "acknowledge_appliance_flag",
                "record_appliance_identifier",
                "flag_energy_cost_device",
                "confirm_appliance_selection",
                "mark_appliance_by_name",
            ),
            descriptions=(
                "Flag the specified appliance by name.",
                "Mark an appliance identifier.",
                "Record the appliance selected for flagging.",
                "Flag the supplied appliance.",
                "Mark the named device.",
                "Acknowledge the selected appliance.",
                "Record an appliance identifier for the cost flag.",
                "Confirm which appliance is flagged.",
                "Mark the provided appliance name.",
                "Report the appliance to flag.",
            ),
            parameters=(Parameter(names=("appliance", "device")),),
        ),
        Tool(
            id="sum_appliance_costs",
            names=("sum_appliance_costs",),
            descriptions=("Return the total cost across the listed appliances.",),
            parameters=(Parameter(("options",)),),
        ),
        Tool(
            id="get_appliance_service_cost",
            names=("get_appliance_service_cost",),
            descriptions=("Quote the standard maintenance fee for an appliance type.",),
            parameters=(Parameter(("appliance_type",)),),
        ),
        Tool(
            id="compute_appliance_cost_share",
            names=("compute_appliance_cost_share",),
            descriptions=("Find one appliance's share of total electricity cost.",),
            parameters=(
                Parameter(("appliance_cost",)),
                Parameter(("total_cost",)),
            ),
        ),
        Tool(
            id="read_appliance_cost_note",
            names=("read_appliance_cost_note",),
            descriptions=("Read the billing annotation for a named appliance.",),
            parameters=(
                Parameter(("appliance",)),
                Parameter(("period",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="largest",
            traces=(
                (
                    User(
                        (
                            "Flag the appliance with the largest electricity cost: {options}.",
                            "Mark the appliance with the highest listed energy cost: {options}.",
                            "Which appliance has the highest electricity cost? Flag it: {options}.",
                            "From {options}, flag the appliance with the greatest energy cost.",
                            "Compare appliance electricity costs {options} and mark the most expensive one.",
                            "Identify and flag the costliest appliance by electricity cost: {options}.",
                            "These are appliance energy costs: {options}. Mark the appliance with the largest cost.",
                            "Flag the device with the maximum listed electricity cost among {options}.",
                            "Choose and mark the appliance incurring the highest electricity cost: {options}.",
                            "Which appliance costs the most in electricity? Mark it using {options}.",
                            "Flag the highest-cost appliance based on these energy costs: {options}.",
                            "Review {options} and mark the appliance with the largest electricity expense.",
                        )
                    ),
                    Call("energy_largest_appliance_cost"),
                    Assistant(("{result}", "Done. {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="total_cost",
            traces=(
                (
                    User(
                        (
                            "Here are the appliance electricity costs: {options}. What did they cost together?",
                            "Add all the listed electricity expenses: {options}.",
                        )
                    ),
                    Call("sum_appliance_costs"),
                    Assistant(("The appliances cost ${result} in total.",)),
                ),
            ),
            cases=sum_cost_cases,
        ),
        Task(
            id="service_fee",
            traces=(
                (
                    User(
                        (
                            "What is the maintenance fee for a {appliance_type} on the sample service price list?",
                            "Read the standard service charge for a {appliance_type} in the sample maintenance catalog, not its electricity cost.",
                        )
                    ),
                    Call("get_appliance_service_cost"),
                    Assistant(("The listed service fee is ${result}.",)),
                ),
            ),
            cases=service_fee_cases,
        ),
        Task(
            id="cost_share",
            traces=(
                (
                    User(
                        (
                            "One appliance cost ${appliance_cost} to run out of ${total_cost} in total. What percent of the total is that, to one decimal place?",
                            "An appliance accounts for ${appliance_cost} of the ${total_cost} electricity bill. Calculate its share as a percentage to one decimal place.",
                        )
                    ),
                    Call("compute_appliance_cost_share"),
                    Assistant(("The appliance accounts for {result}% of the total.",)),
                ),
            ),
            cases=cost_share_cases,
        ),
        Task(
            id="billing_note",
            traces=(
                (
                    User(
                        (
                            "What note accompanies the {appliance} entry for {period} in the sample billing log?",
                            "Read the comment recorded alongside the {period} cost for the {appliance} in the sample ledger.",
                        )
                    ),
                    Call("read_appliance_cost_note"),
                    Assistant(("Billing note: {result}",)),
                ),
            ),
            cases=billing_note_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_largest_appliance_cost": (prepare, resolve),
    "sum_appliance_costs": (direct_case, resolve_sum_appliance_costs),
    "get_appliance_service_cost": (direct_case, resolve_get_appliance_service_cost),
    "compute_appliance_cost_share": (direct_case, resolve_compute_appliance_cost_share),
    "read_appliance_cost_note": (direct_case, resolve_read_appliance_cost_note),
}
