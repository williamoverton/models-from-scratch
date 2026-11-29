from decimal import Decimal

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
        yield {
            "hours": str(rng.randint(1, 8)),
            "rate": str(rng.choice((10, 15, 20, 25))),
            "deposit": str(rng.choice((20, 30, 50))),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(hours, rate, deposit):
    total = Decimal(hours) * Decimal(rate) + Decimal(deposit)
    return f"${total:.2f}"


def deposit_refund_cases(rng, count):
    for _ in range(count):
        deposit_cents = rng.choice((2000, 3000, 5000, 7500))
        deduction_cents = rng.choice(
            (0, deposit_cents, rng.randint(25, deposit_cents - 1))
        )
        yield {
            "deposit": f"{Decimal(deposit_cents).scaleb(-2):.2f}",
            "deduction": f"{Decimal(deduction_cents).scaleb(-2):.2f}",
        }


def resolve_deposit_refund(deposit, deduction):
    return format(Decimal(deposit) - Decimal(deduction), ".2f")


def time_charge_cases(rng, count):
    for _ in range(count):
        yield {
            "hours": rng.choice(("1", "1.5", "2", "2.5", "3", "4", "6")),
            "hourly_rate": str(rng.randint(8, 60)),
        }


def resolve_time_charge(hours, hourly_rate):
    return format(Decimal(hours) * Decimal(hourly_rate), ".2f")


SHELTER_BOOKINGS = {
    ("Oak Shelter", "2026-07-11", "09:00–12:00"): "already reserved",
    ("Oak Shelter", "2026-07-11", "13:00–16:00"): "available",
    ("Fern Shelter", "2026-07-11", "09:00–12:00"): "available",
    ("Fern Shelter", "2026-07-12", "09:00–12:00"): "closed for maintenance",
    ("Willow Shelter", "2026-07-12", "13:00–16:00"): "already reserved",
}


def shelter_opening_cases(rng, count):
    for _ in range(count):
        shelter, date, time_slot = rng.choice(tuple(SHELTER_BOOKINGS))
        yield {"shelter": shelter, "date": date, "time_slot": time_slot}


def resolve_shelter_opening(shelter, date, time_slot):
    return SHELTER_BOOKINGS[shelter, date, time_slot]


SCHEMA = Schema(
    id="civic_park_reservation_fee",
    tools=(
        Tool(
            id="civic_park_reservation_fee",
            names=(
                "calculate_park_reservation_total",
                "calculate_reservation_fee",
                "compute_park_booking_upfront",
                "sum_reservation_rate_and_deposit",
                "find_park_reservation_charge",
                "calculate_park_booking_total",
                "compute_reservation_upfront_total",
                "determine_park_booking_payment",
                "calculate_hourly_reservation_total",
                "compute_park_fee_with_deposit",
            ),
            descriptions=(
                "Calculate the upfront reservation total as hours times hourly rate plus deposit.",
                "Calculate park reservation charges including the deposit.",
                "Multiply reservation hours by the hourly rate and add the deposit.",
                "Find the upfront park booking payment including the refundable deposit.",
                "Compute the reservation charge plus the specified deposit.",
                "Determine the total due upfront from hours, rate, and deposit.",
                "Calculate park reservation cost as hourly charges plus deposit.",
                "Add the deposit to the product of reservation hours and rate.",
                "Return the upfront reservation total including the deposit.",
                "Compute the amount payable for the park reservation and deposit.",
            ),
            parameters=(
                Parameter(names=("hours", "reservation_hours")),
                Parameter(names=("rate", "hourly_rate")),
                Parameter(names=("deposit", "deposit_amount")),
            ),
        ),
        Tool(
            id="calculate_park_time_charge",
            names=("calculate_park_time_charge",),
            descriptions=("Calculate the hourly use charge without deposits.",),
            parameters=(
                Parameter(("hours",)),
                Parameter(("hourly_rate",)),
            ),
        ),
        Tool(
            id="estimate_park_deposit_refund",
            names=("estimate_park_deposit_refund",),
            descriptions=(
                "Compute the refund payable after a deduction from the deposit.",
            ),
            parameters=(
                Parameter(("deposit",)),
                Parameter(("deduction",)),
            ),
        ),
        Tool(
            id="lookup_shelter_availability",
            names=("lookup_shelter_availability",),
            descriptions=(
                "Show whether a park shelter is available during a time slot.",
            ),
            parameters=(
                Parameter(("shelter",)),
                Parameter(("date",)),
                Parameter(("time_slot",)),
            ),
        ),
        Tool(
            id="price_reservation_extension",
            names=("price_reservation_extension",),
            descriptions=(
                "Calculate the added use charge for extending an existing booking.",
            ),
            parameters=(
                Parameter(("extra_hours",)),
                Parameter(("hourly_rate",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="fee",
            traces=(
                (
                    User(
                        (
                            "A park reservation costs ${rate} per hour for {hours} hours plus a ${deposit} refundable deposit. What is the upfront total?",
                            "Calculate the upfront total for {hours} hours at ${rate}/hour plus a ${deposit} deposit; no other charges apply.",
                            "How much must be paid initially for a {hours}-hour park booking at ${rate} per hour if a ${deposit} refundable deposit is also due?",
                            "Add the ${deposit} deposit to the charge for {hours} hours at ${rate} an hour. Give the park reservation total due upfront.",
                            "A park charges ${rate} hourly and collects a refundable ${deposit} deposit. Work out the upfront payment for {hours} hours.",
                            "For {hours} hours of park use, the hourly rate is ${rate}; the deposit is ${deposit}. What is the combined amount payable upfront?",
                            "Compute the initial park booking payment: multiply {hours} hours by ${rate} per hour, then include the ${deposit} deposit.",
                            "The refundable deposit is ${deposit}, and the park rental lasts {hours} hours at ${rate} per hour. State the total due before the reservation.",
                            "An applicant reserves a park for {hours} hours. At ${rate}/hour with a ${deposit} deposit added, what is the upfront total?",
                            "Find the amount collected at booking when the park charges ${rate} for each of {hours} hours plus a refundable ${deposit} deposit.",
                            "Calculate hours times rate plus deposit for a park reservation: rate ${rate} per hour, deposit ${deposit}, duration {hours} hours. Return the upfront total.",
                            "What initial payment covers a ${deposit} refundable deposit and {hours} hours of park rental at ${rate} hourly?",
                            "A ${deposit} deposit accompanies the hourly charges for a {hours}-hour park reservation at ${rate} per hour. Determine the total due upfront.",
                            "The park booking requires payment for {hours} hours at ${rate}/hour as well as a ${deposit} refundable deposit. How much is due upfront?",
                        )
                    ),
                    Call("civic_park_reservation_fee"),
                    Assistant(
                        ("The upfront total is {result}.", "Pay {result} upfront.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="deposit_refund",
            traces=(
                (
                    User(
                        (
                            "The park collected a ${deposit} refundable deposit and kept ${deduction} for cleanup. How much of the deposit comes back?",
                            "What deposit refund do I get after a ${deduction} deduction from ${deposit}? Exclude the hourly reservation charges.",
                        )
                    ),
                    Call("estimate_park_deposit_refund"),
                    Assistant(("Refund payable: ${result}.",)),
                ),
            ),
            cases=deposit_refund_cases,
        ),
        Task(
            id="time_charge",
            traces=(
                (
                    User(
                        (
                            "I booked the park for {hours} hours at ${hourly_rate} an hour. What are the hourly charges alone, before any deposit?",
                            "Give just the use fee for a {hours}-hour park booking at ${hourly_rate} per hour; leave the deposit out.",
                        )
                    ),
                    Call("calculate_park_time_charge"),
                    Assistant(("Hourly use charge: ${result}.",)),
                ),
            ),
            cases=time_charge_cases,
        ),
        Task(
            id="shelter_opening",
            traces=(
                (
                    User(
                        (
                            "Is {shelter} available from {time_slot} on {date} in the sample park booking calendar?",
                            "Check whether the {date} slot from {time_slot} is free for {shelter}. Do not make a reservation.",
                        )
                    ),
                    Call("lookup_shelter_availability"),
                    Assistant(("That slot is {result}.",)),
                ),
            ),
            cases=shelter_opening_cases,
        ),
    ),
)


SIMULATIONS = {
    "civic_park_reservation_fee": (prepare, resolve),
    "estimate_park_deposit_refund": (prepare, resolve_deposit_refund),
    "calculate_park_time_charge": (prepare, resolve_time_charge),
    "lookup_shelter_availability": (prepare, resolve_shelter_opening),
}
