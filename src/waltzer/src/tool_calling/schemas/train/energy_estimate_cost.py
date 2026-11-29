from decimal import ROUND_HALF_UP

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
        yield {
            "usage_kwh": str(rng.randrange(50, 1501)),
            "rate": f"0.{rng.randrange(8, 40):02d}",
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(usage_kwh, rate):
    return f"{Decimal(usage_kwh) * Decimal(rate):.2f}"


MONTHLY_METER_FEES = {
    "single-register": Decimal("5.50"),
    "dual-register": Decimal("8.25"),
    "interval": Decimal("11.00"),
}
PERIOD_MONTHS = {"one month": 1, "one quarter": 3, "one year": 12}


def price_conversion_cases(rng, count):
    for case in cases(rng, count):
        yield {"rate": case["rate"]}


def meter_fee_cases(rng, count):
    for _ in range(count):
        yield {
            "meter_type": rng.choice(tuple(MONTHLY_METER_FEES)),
            "period": rng.choice(tuple(PERIOD_MONTHS)),
        }


def tax_cases(rng, count):
    for _ in range(count):
        cents = rng.randint(500, 100000)
        yield {
            "subtotal": f"{cents // 100}.{cents % 100:02d}",
            "tax_percent": rng.choice(("3", "5", "7.5", "9")),
        }


def daily_use_cases(rng, count):
    for _ in range(count):
        yield {
            "usage_kwh": str(rng.randrange(50, 1501)),
            "days": str(rng.randrange(28, 32)),
        }


def resolve_convert_kwh_price_to_cents(rate):
    return format((Decimal(rate) * 100).normalize(), "f")


def resolve_quote_meter_service_fee(meter_type, period):
    return f"{MONTHLY_METER_FEES[meter_type] * PERIOD_MONTHS[period]:.2f}"


def resolve_estimate_electricity_tax(subtotal, tax_percent):
    tax = Decimal(subtotal) * Decimal(tax_percent) / 100
    return str(tax.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def resolve_compute_monthly_daily_usage(usage_kwh, days):
    return f"{Decimal(usage_kwh) / Decimal(days):.1f}"


SCHEMA = Schema(
    id="energy_estimate_usage_cost",
    tools=(
        Tool(
            id="energy_estimate_usage_cost",
            names=(
                "estimate_electricity_charge",
                "calculate_usage_cost",
                "compute_energy_only_charge",
                "multiply_usage_by_rate",
                "estimate_kwh_charge",
                "calculate_energy_charge",
                "compute_electricity_usage_cost",
                "price_electricity_consumption",
                "estimate_consumption_charge",
                "calculate_kwh_cost",
            ),
            descriptions=(
                "Multiply kWh by the dollar rate per kWh, excluding other charges.",
                "Estimate the energy-only cost from usage and unit rate.",
                "Calculate usage times the per-kWh rate without fees or taxes.",
                "Compute the electricity consumption charge from kWh and rate.",
                "Find the energy-only price of the supplied consumption.",
                "Multiply electricity usage by its unit price.",
                "Determine the usage charge excluding other charges.",
                "Calculate the cost of kWh at the given dollar rate.",
                "Estimate an electricity charge without fees or taxes.",
                "Compute the energy component of a bill from usage and rate.",
            ),
            parameters=(
                Parameter(names=("usage_kwh", "consumption")),
                Parameter(names=("rate", "dollars_per_kwh")),
            ),
        ),
        Tool(
            id="quote_meter_service_fee",
            names=("quote_meter_service_fee",),
            descriptions=("Look up the fixed meter charge for a billing period.",),
            parameters=(
                Parameter(("meter_type",)),
                Parameter(("period",)),
            ),
        ),
        Tool(
            id="convert_kwh_price_to_cents",
            names=("convert_kwh_price_to_cents",),
            descriptions=("Convert the unit price from dollars to cents per kWh.",),
            parameters=(Parameter(("rate",)),),
        ),
        Tool(
            id="estimate_electricity_tax",
            names=("estimate_electricity_tax",),
            descriptions=("Calculate tax on a supplied electricity subtotal.",),
            parameters=(
                Parameter(("subtotal",)),
                Parameter(("tax_percent",)),
            ),
        ),
        Tool(
            id="compute_monthly_daily_usage",
            names=("compute_monthly_daily_usage",),
            descriptions=("Find average daily kWh across the billing period.",),
            parameters=(
                Parameter(("usage_kwh",)),
                Parameter(("days",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="estimate",
            traces=(
                (
                    User(
                        (
                            "Estimate the energy charge for {usage_kwh} kWh at ${rate} per kWh, excluding all other charges.",
                            "What is the cost of {usage_kwh} kWh at ${rate}/kWh? Ignore fees and taxes.",
                            "Calculate the energy-only charge for {usage_kwh} kWh at ${rate} per kWh; exclude all other charges.",
                            "At ${rate} per kWh, how much does {usage_kwh} kWh cost before any other charges?",
                            "Estimate usage cost for {usage_kwh} kWh at ${rate}/kWh, without fees, taxes or other charges.",
                            "Multiply {usage_kwh} kWh by ${rate} per kWh for the energy charge only; exclude other charges.",
                            "What is the electricity usage charge for {usage_kwh} kWh at a rate of ${rate} per kWh, excluding other charges?",
                            "Find the energy-only price of {usage_kwh} kWh at ${rate}/kWh, with no additional charges.",
                            "A customer used {usage_kwh} kWh at ${rate} per kWh. Calculate the charge for usage alone, excluding all other charges.",
                            "Compute the consumption cost for {usage_kwh} kWh at ${rate} per kWh; do not include other charges.",
                            "Estimate the bill's energy component for {usage_kwh} kWh priced at ${rate}/kWh, excluding everything else.",
                            "Ignoring all other charges, calculate the cost of {usage_kwh} kWh at ${rate} per kWh.",
                        )
                    ),
                    Call("energy_estimate_usage_cost"),
                    Assistant(
                        (
                            "The energy-only cost is ${result}.",
                            "Estimated usage charge: ${result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="price_cents",
            traces=(
                (
                    User(
                        (
                            "The price is ${rate} per kWh. How many cents per kWh is that?",
                            "Express the dollar rate of {rate} per kilowatt-hour in cents per kilowatt-hour.",
                        )
                    ),
                    Call("convert_kwh_price_to_cents"),
                    Assistant(("The rate is {result} cents per kWh.",)),
                ),
            ),
            cases=price_conversion_cases,
        ),
        Task(
            id="meter_fee",
            traces=(
                (
                    User(
                        (
                            "What fixed meter charge does the sample tariff list for a {meter_type} meter over {period}?",
                            "For a {meter_type} meter billed for {period}, quote only the fixed fee on the sample schedule.",
                        )
                    ),
                    Call("quote_meter_service_fee"),
                    Assistant(("The fixed meter charge is ${result}.",)),
                ),
            ),
            cases=meter_fee_cases,
        ),
        Task(
            id="tax_amount",
            traces=(
                (
                    User(
                        (
                            "An electricity subtotal of ${subtotal} is taxed at {tax_percent}%. How much is the tax alone, rounded to cents?",
                            "Find just the tax charged on ${subtotal} at {tax_percent}%; round half up to the nearest cent.",
                        )
                    ),
                    Call("estimate_electricity_tax"),
                    Assistant(("The tax is ${result}.",)),
                ),
            ),
            cases=tax_cases,
        ),
        Task(
            id="daily_usage",
            traces=(
                (
                    User(
                        (
                            "I used {usage_kwh} kWh in {days} days. What was the average daily usage to one decimal place?",
                            "Divide a billing-period consumption of {usage_kwh} kWh over its {days} days, and report kWh per day to one decimal place.",
                        )
                    ),
                    Call("compute_monthly_daily_usage"),
                    Assistant(("Average use was {result} kWh per day.",)),
                ),
            ),
            cases=daily_use_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_estimate_usage_cost": (prepare, resolve),
    "convert_kwh_price_to_cents": (direct_case, resolve_convert_kwh_price_to_cents),
    "quote_meter_service_fee": (direct_case, resolve_quote_meter_service_fee),
    "estimate_electricity_tax": (direct_case, resolve_estimate_electricity_tax),
    "compute_monthly_daily_usage": (direct_case, resolve_compute_monthly_daily_usage),
}
