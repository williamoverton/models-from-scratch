from decimal import Decimal

from datetime import date, timedelta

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
    first = date(2020, 1, 1)
    for _ in range(count):
        day = first + timedelta(days=rng.randrange(3652))
        yield {"reading_date": day.isoformat(), "start_day": str(rng.randrange(1, 29))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(reading_date, start_day):
    day = date.fromisoformat(reading_date)
    start = int(start_day)
    year, month = day.year, day.month
    if day.day < start:
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    period_start = date(year, month, start)
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    period_end = date(next_year, next_month, start) - timedelta(days=1)
    return f"{period_start.isoformat()} through {period_end.isoformat()}"


def cycle_index_cases(rng, count):
    for i in range(count):
        if i % 5 == 0:
            reading, start = (
                date(rng.choice((2024, 2028, 2032)), 2, 29),
                rng.randint(1, 28),
            )
        elif i % 5 == 1:
            reading, start = (
                date(rng.randint(2024, 2035), 1, rng.randint(1, 14)),
                rng.randint(15, 28),
            )
        elif i % 5 == 2:
            start = rng.randint(1, 28)
            reading = date(rng.randint(2024, 2035), rng.randint(1, 12), start)
        else:
            reading = date(2024, 1, 1) + timedelta(days=rng.randrange(4383))
            start = rng.randint(1, 28)
        yield {"reading_date": reading.isoformat(), "start_day": str(start)}


def cycle_day_index(reading_date, start_day):
    reading = date.fromisoformat(reading_date)
    start = int(start_day)
    cycle_month = (
        reading if reading.day >= start else reading.replace(day=1) - timedelta(days=1)
    )
    return str((reading - cycle_month.replace(day=start)).days + 1)


def next_reading_cases(rng, count):
    for case in cycle_index_cases(rng, count):
        yield {"reading_date": case["reading_date"], "reading_day": case["start_day"]}


def next_reading(reading_date, reading_day):
    reading = date.fromisoformat(reading_date)
    scheduled = reading.replace(day=int(reading_day))
    if scheduled <= reading:
        year, month = (
            (reading.year + 1, 1)
            if reading.month == 12
            else (reading.year, reading.month + 1)
        )
        scheduled = date(year, month, int(reading_day))
    return scheduled.isoformat()


def charge_cases(rng, count):
    for _ in range(count):
        days = rng.randint(28, 31)
        cents = rng.randint(950, 3850)
        yield {
            "monthly_charge": f"{cents // 100}.{cents % 100:02d}",
            "service_days": str(rng.randint(1, days)),
            "cycle_days": str(days),
        }


def prorated_charge(monthly_charge, service_days, cycle_days):
    return f"${Decimal(monthly_charge) * int(service_days) / int(cycle_days):.2f}"


SCHEMA = Schema(
    id="energy_billing_period_for_date",
    tools=(
        Tool(
            id="energy_billing_period_for_date",
            names=(
                "find_billing_period",
                "calculate_billing_cycle",
                "billing_period_for_date",
                "get_billing_cycle_dates",
                "compute_billing_period",
                "monthly_billing_period",
                "date_billing_cycle",
                "find_cycle_containing_date",
                "calculate_cycle_bounds",
                "get_period_for_reading",
            ),
            descriptions=(
                "Find the inclusive monthly billing period containing a date, starting on the given day each month.",
                "Compute a monthly cycle’s inclusive start and end for a reading date.",
                "Return the monthly billing cycle containing the reading date for a start day from 1 to 28.",
                "Calculate inclusive cycle boundaries for a date and monthly start day from 1 through 28.",
                "Find the start and end of the billing period containing a reading date, given a monthly start day.",
                "Determine the inclusive monthly billing interval for a date using the specified start day.",
                "Compute the cycle containing a reading date, ending the day before the next monthly start.",
                "Return the inclusive dates of the monthly cycle containing a reading date.",
                "Calculate the billing interval containing a reading date using a recurring monthly start day.",
                "Get the inclusive monthly cycle boundaries for a reading date and start day.",
            ),
            parameters=(
                Parameter(names=("reading_date", "date")),
                Parameter(names=("start_day", "cycle_start_day")),
            ),
        ),
        Tool(
            id="next_meter_reading_day",
            names=("next_meter_reading_day",),
            descriptions=(
                "Find the next scheduled meter reading strictly after a date.",
            ),
            parameters=(Parameter(("reading_date",)), Parameter(("reading_day",))),
        ),
        Tool(
            id="billing_cycle_day_index",
            names=("billing_cycle_day_index",),
            descriptions=(
                "Return the one-based day number of a reading within its monthly cycle.",
            ),
            parameters=(Parameter(("reading_date",)), Parameter(("start_day",))),
        ),
        Tool(
            id="project_invoice_due_date",
            names=("project_invoice_due_date",),
            descriptions=("Add the payment term to an invoice issue date.",),
            parameters=(
                Parameter(("invoice_date",)),
                Parameter(("payment_term_days",)),
            ),
        ),
        Tool(
            id="prorate_energy_service_charge",
            names=("prorate_energy_service_charge",),
            descriptions=(
                "Calculate the portion of a fixed charge owed for a stated number of service days.",
            ),
            parameters=(
                Parameter(("monthly_charge",)),
                Parameter(("service_days",)),
                Parameter(("cycle_days",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="period",
            traces=(
                (
                    User(
                        (
                            "For the date {reading_date}, find the inclusive monthly billing period when each cycle begins on day {start_day} and ends the day before the next start.",
                            "A billing cycle starts on day {start_day} of every month. What inclusive start and end contain {reading_date}?",
                            "Find the inclusive billing-cycle start and end containing {reading_date}; cycles start on day {start_day} each month and end the day before the next start.",
                            "Monthly cycles begin on day {start_day} and end the day before the next start. Which inclusive period contains {reading_date}?",
                            "For reading date {reading_date}, calculate the inclusive monthly cycle bounds when the start day is {start_day}.",
                            "Give the inclusive start and end of the monthly billing period covering {reading_date}, with each cycle starting on day {start_day}.",
                            "A cycle runs from day {start_day} each month through the day before the next start. Find the inclusive period for {reading_date}.",
                            "What are the inclusive billing dates surrounding {reading_date} if each monthly cycle starts on day {start_day}?",
                            "Determine the monthly billing interval containing {reading_date}, inclusive at both ends, starting on day {start_day}.",
                            "Given a monthly cycle start day of {start_day}, return inclusive period boundaries for {reading_date}.",
                            "The reading is dated {reading_date}; identify its inclusive monthly billing period with start day {start_day}.",
                            "Which inclusive start and end dates bound {reading_date} when billing cycles begin on day {start_day} every month?",
                        )
                    ),
                    Call("energy_billing_period_for_date"),
                    Assistant(
                        (
                            "The billing period is {result}.",
                            "The date falls in {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="cycle_index",
            traces=(
                (
                    User(
                        (
                            "A meter was read on {reading_date}. What numbered day of its cycle is that if cycles start on day {start_day} each month? Start counting at 1.",
                            "If each month’s billing cycle begins on day {start_day}, give the cycle day number for {reading_date}. The first day is day 1.",
                        )
                    ),
                    Call("billing_cycle_day_index"),
                    Assistant(
                        ("It is day {result} of the cycle.", "Cycle day: {result}.")
                    ),
                ),
            ),
            cases=cycle_index_cases,
        ),
        Task(
            id="next_reading",
            traces=(
                (
                    User(
                        (
                            "Meters are read on day {reading_day} of every month. Give the next scheduled reading date strictly after {reading_date}.",
                            "The recurring meter visit is on day {reading_day} each month. When is the first visit after {reading_date}, not counting that date?",
                        )
                    ),
                    Call("next_meter_reading_day"),
                    Assistant(
                        (
                            "Next reading: {result}.",
                            "The next visit is scheduled for {result}.",
                        )
                    ),
                ),
            ),
            cases=next_reading_cases,
        ),
        Task(
            id="prorate_charge",
            traces=(
                (
                    User(
                        (
                            "The fixed charge is ${monthly_charge} for the {cycle_days}-day cycle, but service ran for {service_days} days. Prorate by days and round to cents with ties to even.",
                            "For {service_days} service days out of {cycle_days}, how much of the ${monthly_charge} fixed charge applies? Round to cents with ties to even.",
                        )
                    ),
                    Call("prorate_energy_service_charge"),
                    Assistant(
                        (
                            "Prorated fixed charge: {result}.",
                            "The service days cost {result}.",
                        )
                    ),
                ),
            ),
            cases=charge_cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_billing_period_for_date": (prepare, resolve),
    "billing_cycle_day_index": (prepare, cycle_day_index),
    "next_meter_reading_day": (prepare, next_reading),
    "prorate_energy_service_charge": (prepare, prorated_charge),
}
