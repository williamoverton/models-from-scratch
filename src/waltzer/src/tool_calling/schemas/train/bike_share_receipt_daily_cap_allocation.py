"""Allocate a shared fare cap using the day's receipt, rules and eligibility archive."""

from itertools import product
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _catalog():
    rng = Random(557192)
    numbers = iter(rng.sample(range(1000, 10000), 2040))
    days, terms, rosters, rides, exports = {}, {}, {}, {}, {}
    for _ in range(340):
        day, policy, roster = (str(next(numbers)) for _ in range(3))
        order = tuple(f"R{next(numbers)}" for _ in range(3))
        limit = rng.choice((250, 300, 350, 400, 500, 600, None, None))
        terms[policy] = limit
        for ride in order:
            fare = rng.choice((125, 150, 175, 200, 225, 250))
            fee = rng.choice((0, 0, 20, 30, 50))
            category, status = rng.choice(
                (
                    ("pass ride", "eligible"),
                    ("pass ride", "eligible"),
                    ("guest ride", "ineligible"),
                    ("voucher ride", "ineligible"),
                    ("pass field missing", "unknown"),
                )
            )
            rides[ride] = (fare, fee, category, status)
        days[day] = (policy, roster, order)
        rosters[roster] = order
        fee_sum = sum(rides[ride][1] for ride in order)
        exports[day] = max(0, fee_sum + rng.choice((0, 0, 0, 10, -10)))
    return days, terms, rosters, rides, exports


DAYS, TERMS, ROSTERS, RIDES, EXPORTS = _catalog()


def _receipt(day):
    policy, roster, order = DAYS[day]
    return {
        "policy": policy,
        "index": roster,
        "ordered_rides": "; ".join(
            f"{ride} fare {RIDES[ride][0]}, fee {RIDES[ride][1]}" for ride in order
        ),
    }


def _terms(policy):
    limit = TERMS[policy]
    return {
        "cap": "unrecorded" if limit is None else f"{limit}c",
        "rule": "Apply in ride order to eligible fares only. Other fares and all fees are outside the cap.",
    }


def _roster(index):
    return {
        "eligibility": "; ".join(f"{ride} {RIDES[ride][3]}" for ride in ROSTERS[index])
    }


def _ride(ride):
    fare, fee, category, status = RIDES[ride]
    return {
        "fare_cents": fare,
        "fee_cents": fee,
        "classification": category,
        "eligibility": status,
    }


def _fee_export(day):
    return {"fees_cents": EXPORTS[day]}


def _span(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def _allocation(day):
    policy, _, order = DAYS[day]
    limit = TERMS[policy]
    rows = [RIDES[ride] for ride in order]
    options = [
        {"eligible": (True,), "ineligible": (False,), "unknown": (False, True)}[row[3]]
        for row in rows
    ]
    fees = (
        ", ".join(f"{ride} {row[1]}" for ride, row in zip(order, rows) if row[1])
        or "none"
    )
    fee_sum = sum(row[1] for row in rows)
    fee_reply = f"Exempt fees {fee_sum} ({fees})."
    uncapped = ", ".join(
        f"{ride} {row[0]}" for ride, row in zip(order, rows) if row[3] == "ineligible"
    )
    uncapped_reply = f"Confirmed outside-cap fares: {uncapped or 'none'}."
    if limit is None and any(True in choices for choices in options):
        low = fee_sum + sum(
            fare for fare, _, _, status in rows if status == "ineligible"
        )
        high = fee_sum + sum(fare for fare, _, _, _ in rows)
        return (
            f"Cap amount missing; no exact allocation. {uncapped_reply} {fee_reply} "
            f"Day total: {low}–{high} (fees plus confirmed outside-cap fares up to fees plus all fares)."
        )
    candidates = []
    cap_paid = []
    for eligible in product(*options):
        remaining = limit or 0
        charged = []
        for (fare, _, _, _), counts in zip(rows, eligible):
            amount = min(remaining, fare) if counts else fare
            charged.append(amount)
            if counts:
                remaining -= amount
        candidates.append(charged)
        cap_paid.append(
            sum(amount for amount, counts in zip(charged, eligible) if counts)
        )
    per_ride = ", ".join(
        f"{ride} {_span(amounts)}" for ride, amounts in zip(order, zip(*candidates))
    )
    total = _span([sum(charged) + fee_sum for charged in candidates])
    note = (
        " Ranges reflect possible eligibility, not independent choices."
        if any(len(choices) > 1 for choices in options)
        else ""
    )
    return f"Charged fares: {per_ride}. Applied to cap: {_span(cap_paid)}. {uncapped_reply} {fee_reply} Day total: {total}.{note}"


def _cases(rng, count):
    days = tuple(DAYS)
    for _ in range(count):
        day = rng.choice(days)
        policy, _, order = DAYS[day]
        fee_sum = sum(RIDES[ride][1] for ride in order)
        yield {
            "day": day,
            "policy": policy,
            "ride": rng.choice(order),
            "allocation": _allocation(day),
            "fee_sum": str(fee_sum),
            "fee_check": "They agree." if fee_sum == EXPORTS[day] else "They disagree.",
        }


DAY = Parameter(("day", "day_receipt"))
POLICY = Parameter(("policy", "cap_rule"))
RIDE = Parameter(("ride", "trip_ref"))
RECEIPT = Call("receipt", day="{day}", save_as="receipt")

SCHEMA = Schema(
    id="bike_share_receipt_daily_cap_allocation",
    tools=(
        Tool(
            "receipt",
            ("read_daily_fare_receipt", "bike_day_charge_rows"),
            (
                "Read ordered ride fares and exempt fees in cents, with cap policy and eligibility index.",
                "Fetch the day bill and its two rule references.",
            ),
            (DAY,),
        ),
        Tool(
            "terms",
            ("read_day_cap_terms", "archived_fare_cap_rule"),
            (
                "Read shared cap amount and application order by policy code.",
                "Look up archived cap terms, including unavailable limits.",
            ),
            (POLICY,),
        ),
        Tool(
            "roster",
            ("read_day_eligibility", "lookup_cap_eligibility_index"),
            (
                "Read eligibility for each ride in the referenced index.",
                "Read known and unknown fare eligibility from the day's roster.",
            ),
            (Parameter(("index", "eligibility_ref")),),
        ),
        Tool(
            "ride",
            ("read_trip_fare_evidence", "single_ride_cap_classification"),
            (
                "Read one ride's fare, exempt fee and recorded fare class.",
                "Inspect the charge and eligibility evidence for an individual ride.",
            ),
            (RIDE,),
        ),
        Tool(
            "fee_export",
            ("read_posted_day_fee_total", "day_exempt_fee_extract"),
            (
                "Read the independent posting export's exempt fee total in cents.",
                "Fetch exported fees, excluding all fares.",
            ),
            (DAY,),
        ),
    ),
    tasks=(
        Task(
            "allocate_day",
            (
                (
                    User(
                        (
                            "Allocate receipt day {day}'s shared cap in ride order. Give charged fares, separate fees and the supported total or bounds.",
                            "How much fare should each ride on day bill {day} pay under the shared cap? Separate fees and flag missing terms or eligibility.",
                            "Reconstruct day {day}'s cap allocation using the rules and ride eligibility. Show possible ranges; don't treat the fees as capped.",
                        )
                    ),
                    RECEIPT,
                    Call("terms", policy="{receipt.policy}", save_as="terms"),
                    Call("roster", index="{receipt.index}"),
                    Assistant(("Cents. {allocation}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_terms",
            (
                (
                    User(
                        (
                            "What limit and ordering rule are recorded for cap policy {policy}? Don't apply it to any day.",
                            "Read policy {policy} itself and say if its cap amount is missing.",
                            "Look up {policy}'s archived cap terms and what charges are outside the cap.",
                        )
                    ),
                    Call("terms", policy="{policy}"),
                    Assistant(("Limit: {result.cap}. {result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_ride",
            (
                (
                    User(
                        (
                            "Read the fare evidence for ride {ride}, including which class was recorded. No day allocation.",
                            "For {ride} alone, show fare, separate fee and cap eligibility as recorded.",
                            "What's the archived fare and fee split for {ride}, and is its eligibility known?",
                        )
                    ),
                    Call("ride", ride="{ride}"),
                    Assistant(
                        (
                            "Fare {result.fare_cents}c; fee {result.fee_cents}c. {result.classification}: {result.eligibility}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_fee_sum",
            (
                (
                    User(
                        (
                            "Compare {day}'s exported exempt fees with the receipt fee lines only. Leave out all fares.",
                            "Does the independent fee total for day bill {day} match its itemized fees?",
                            "Check receipt day {day}'s nonfare fees against the posting export, without allocating its cap.",
                        )
                    ),
                    Call("fee_export", day="{day}", save_as="export"),
                    RECEIPT,
                    Assistant(
                        (
                            "Receipt fees sum to {fee_sum}c; export shows {export.fees_cents}c. {fee_check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_before_claim",
            (
                (
                    User(
                        (
                            "I might request a refund later for day bill {day}. For now just show the fare and fee lines.",
                            "Before I decide whether to dispute day {day}, read its receipt rows. Don't request anything.",
                            "I haven't decided what to do about {day}. Pull the day receipt's ride amounts only, no refund.",
                        )
                    ),
                    RECEIPT,
                    Assistant(
                        (
                            "Receipt in ride order, cents: {receipt.ordered_rides}. No change made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "receipt": (direct_case, _receipt),
    "terms": (direct_case, _terms),
    "roster": (direct_case, _roster),
    "ride": (direct_case, _ride),
    "fee_export": (direct_case, _fee_export),
}
