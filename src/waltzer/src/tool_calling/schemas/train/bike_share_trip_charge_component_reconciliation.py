"""Reconcile receipt components without treating an adjustment as a fare line."""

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
    rng = Random(48261)
    ids = iter(rng.sample(range(1000, 10000), 720))
    data, tariffs = {}, {}
    for _ in range(360):
        trip, plan = f"R{next(ids)}", f"P{next(ids)}"
        meter = rng.randrange(12, 53)
        minutes = meter + rng.choice((0, 0, 0, -2, 3))
        base = rng.choice((150, 200, 250, 300))
        included = rng.choice((15, 20, 30))
        rate = rng.choice((10, 15, 20))
        tax_pct = rng.choice((5, 8, 10))
        extra = max(0, minutes - included) * rate
        tax = (base + extra) * tax_pct // 100
        lines = [base, extra, tax]
        changed = rng.randrange(3)
        lines[changed] = rng.choice(
            (None, lines[changed], lines[changed] + rng.choice((5, 10, 25)))
        )
        terms = [base, included, rate, tax_pct]
        if rng.random() < 0.55:
            terms[rng.randrange(4)] = None
        adjustment = rng.choice((0, -25, -50, 20))
        target = rng.choice(("base", "overage", "tax", None)) if adjustment else None
        metered_extra = max(0, meter - included) * rate
        metered_fare = base + metered_extra
        control = (
            metered_fare
            + metered_fare * tax_pct // 100
            + adjustment
            + rng.choice((0, 0, 0, -15, 20))
        )
        tariffs[plan] = terms
        data[trip] = (plan, minutes, lines, adjustment, target, control, meter)
    return data, tariffs


TRIPS, TARIFFS = _catalog()
COMPONENTS = ("base", "overage", "tax")


def _value(value):
    return "missing" if value is None else str(value)


def _receipt(trip):
    plan, minutes, lines, adjustment, target, _, _ = TRIPS[trip]
    return {
        "tariff": plan,
        "minutes": minutes,
        "lines": "; ".join(
            f"{name} {_value(value)}" for name, value in zip(COMPONENTS, lines)
        ),
        "adjustment": _adjustment_text(adjustment, target),
    }


def _adjustment_text(amount, target):
    if not amount:
        return "none recorded"
    return (
        f"{amount:+d}, linked to {target}"
        if target
        else f"{amount:+d}, no component link"
    )


def _tariff(tariff):
    base, included, rate, tax = TARIFFS[tariff]
    fields = tuple(
        f"{value}{unit}" if value is not None else "missing"
        for value, unit in zip((base, included, rate, tax), ("c", " min", "c/min", "%"))
    )
    return {
        "terms": f"base {fields[0]}; included {fields[1]}; extra {fields[2]}; tax rate {fields[3]} on base+extra, round down"
    }


def _adjustments(trip):
    _, _, _, amount, target, _, _ = TRIPS[trip]
    return {"rows": _adjustment_text(amount, target)}


def _settlement(trip):
    return {"gross": TRIPS[trip][5]}


def _meter(trip):
    return {"minutes": TRIPS[trip][6]}


def _findings(trip):
    plan, minutes, lines, amount, target, control, meter = TRIPS[trip]
    base, included, rate, pct = TARIFFS[plan]
    extra = None
    if included is not None:
        if minutes <= included:
            extra = 0
        elif rate is not None:
            extra = (minutes - included) * rate
    tax = (base + extra) * pct // 100 if None not in (base, extra, pct) else None
    findings = []
    for name, actual, expected in zip(COMPONENTS, lines, (base, extra, tax)):
        if actual is None or expected is None:
            findings.append(
                f"{name}: receipt {_value(actual)}, expected {_value(expected)}"
            )
        elif actual == expected:
            findings.append(f"{name}: {actual} matches")
        else:
            findings.append(f"{name}: {actual} vs {expected} expected")
    if amount:
        findings.append(
            f"adjustment {amount:+d} separately linked to {target}"
            if target
            else f"adjustment {amount:+d} stays unallocated"
        )
    if None in lines:
        comparison = f"Settlement records {control}c; a missing receipt line prevents checking the full gross."
    else:
        gross = sum(lines) + amount
        comparison = (
            f"Receipt lines plus adjustment and settlement both total {gross}c."
            if gross == control
            else f"Receipt lines plus adjustment total {gross}c; settlement shows {control}c. They disagree."
        )
    duration = (
        f"Both sources show {meter} minutes."
        if meter == minutes
        else f"The meter shows {meter} minutes; the receipt says {minutes}. They disagree."
    )
    return "; ".join(findings), comparison, duration


def _cases(rng, count):
    trips = tuple(TRIPS)
    for _ in range(count):
        trip = rng.choice(trips)
        findings, comparison, duration = _findings(trip)
        yield {
            "trip": trip,
            "tariff": TRIPS[trip][0],
            "findings": findings,
            "comparison": comparison,
            "duration": duration,
        }


TRIP = Parameter(("trip", "receipt_trip"))
TARIFF = Parameter(("tariff", "plan_code"))
RECEIPT = Call("receipt", trip="{trip}", save_as="receipt")

SCHEMA = Schema(
    id="bike_share_trip_charge_component_reconciliation",
    tools=(
        Tool(
            "receipt",
            ("read_trip_charge_lines", "trip_receipt_detail"),
            (
                "Read printed duration, tariff code, fare lines in cents and separate adjustment.",
                "Show trip receipt components and their pricing reference.",
            ),
            (TRIP,),
        ),
        Tool(
            "tariff",
            ("read_bike_tariff", "bike_price_terms"),
            (
                "Read archived base, included minutes, overage and tax terms by code.",
                "Fetch fare rules; missing terms are not zero.",
            ),
            (TARIFF,),
        ),
        Tool(
            "adjustments",
            ("trip_adjustment_rows", "inspect_charge_adjustment"),
            (
                "Read the separate adjustment and any explicit component link; no edits.",
                "Inspect adjustment evidence without repricing.",
            ),
            (TRIP,),
        ),
        Tool(
            "settlement",
            ("settled_trip_gross", "read_trip_settlement"),
            (
                "Read gross cents from the independent settlement file.",
                "Fetch the recorded settlement total, not a receipt sum.",
            ),
            (TRIP,),
        ),
        Tool(
            "meter",
            ("read_ride_meter_minutes", "trip_timer_record"),
            (
                "Read independently recorded trip duration in minutes.",
                "Fetch the ride timer log rather than printed receipt time.",
            ),
            (TRIP,),
        ),
    ),
    tasks=(
        Task(
            "reconcile_parts",
            (
                (
                    User(
                        (
                            "Reconcile base, overage and tax separately on {trip} from the receipt and tariff. Keep adjustments apart.",
                            "Which parts of {trip}'s receipt match its tariff? Check base, extra minutes and tax; leave unlinked adjustments unallocated.",
                            "Audit {trip} by component against the archived rates. Flag gaps and don't fold adjustments into fare lines.",
                        )
                    ),
                    RECEIPT,
                    Call("tariff", tariff="{receipt.tariff}"),
                    Assistant(("In cents: {findings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rules",
            (
                (
                    User(
                        (
                            "Show just archived tariff {tariff}'s base, extra-minute and tax rules.",
                            "What pricing terms are on file for {tariff}? Don't price a trip.",
                            "Look up {tariff} itself, including any missing fare terms.",
                        )
                    ),
                    Call("tariff", tariff="{tariff}"),
                    Assistant(("{result.terms}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_before_change",
            (
                (
                    User(
                        (
                            "I may ask for a correction on {trip} later. For now, is there an adjustment with a component link?",
                            "Look for the adjustment on {trip}; don't reassign it to a fare line.",
                            "Before I decide what to do with {trip}, just read its adjustment and any recorded link.",
                        )
                    ),
                    Call("adjustments", trip="{trip}"),
                    Assistant(("Adjustment (cents): {result.rows}. Nothing changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_gross",
            (
                (
                    User(
                        (
                            "Does the settlement gross for {trip} agree with all receipt lines plus its adjustment? Don't assume missing means zero.",
                            "Check {trip}'s printed charges including the separate adjustment against the settlement total.",
                            "Compare the independent gross on file for {trip} to the receipt sum, or say why it can't be checked.",
                        )
                    ),
                    Call("settlement", trip="{trip}", save_as="settled"),
                    RECEIPT,
                    Assistant(("{comparison}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_duration",
            (
                (
                    User(
                        (
                            "Compare {trip}'s ride timer to the minutes printed on its receipt. Don't recalculate charges.",
                            "Do the independently metered and billed minutes for {trip} agree?",
                            "Check {trip}'s receipt duration against its ride timer, not against the included minutes.",
                        )
                    ),
                    Call("meter", trip="{trip}", save_as="meter"),
                    RECEIPT,
                    Assistant(("{duration}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "receipt": (direct_case, _receipt),
    "tariff": (direct_case, _tariff),
    "adjustments": (direct_case, _adjustments),
    "settlement": (direct_case, _settlement),
    "meter": (direct_case, _meter),
}
