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


def _charge(used, base, included, cutoff, mid, high):
    return (
        base + max(0, min(used, cutoff) - included) * mid + max(0, used - cutoff) * high
    )


def _build_accounts():
    rng = Random(7496)
    accounts = {}
    for _ in range(160):
        ref = f"{rng.randrange(16**12):012x}"
        base = rng.choice((400, 600, 800))
        included = rng.choice((20, 40, 50))
        cutoff = included + rng.choice((15, 25, 30))
        mid = rng.choice((5, 10, 15))
        high = mid + rng.choice((5, 10, 15))
        actual = rng.randint(included - 10, cutoff + 27)
        # The metering feed can lag the independent billing snapshot.
        meter = actual - rng.choice((0, 0, 0, 4, 8))
        terms = f"base={base} included={included} cutoff={cutoff} mid={mid} high={high}"
        posted = _charge(actual, base, included, cutoff, mid, high)
        accounts[ref] = (meter, terms, posted)
    return accounts


ACCOUNTS = _build_accounts()


def _usage(account):
    return {"units": ACCOUNTS[account][0]}


def _plan(account):
    return ACCOUNTS[account][1]


def _price(units, plan, extra):
    terms = {
        key: int(value) for key, value in (pair.split("=", 1) for pair in plan.split())
    }
    used, final = int(units), int(units) + int(extra)
    return {"current": _charge(used, **terms), "projected": _charge(final, **terms)}


def _invoice(account):
    return {"cents": ACCOUNTS[account][2]}


def _verify(calculated, posted):
    gap = int(calculated) - int(posted)
    return {"status": "agree" if gap == 0 else "disagree", "gap": gap}


def _cases(rng, count):
    refs = tuple(ACCOUNTS)
    for _ in range(count):
        yield {"account": rng.choice(refs), "extra": rng.randint(8, 65)}


ACCOUNT = Parameter(("account", "subscription_ref"))
USAGE = Call("usage", save_as="meter", account="{account}")
PLAN = Call("plan", save_as="plan", account="{account}")
CURRENT = Call("price", save_as="cost", units="{meter.units}", plan="{plan}", extra="0")
INVOICE = Call("invoice", save_as="bill", account="{account}")
NEEDS_FORECAST = (
    User(
        (
            "Check how many units {account} has used so far. I need a cycle forecast too, but don't assume how much I have left to use.",
            "For {account}, start with the meter. Can you project the end charge? I haven't settled on a future usage estimate yet.",
            "Look up the units used on {account}; I'd like a forecast once we know the expected remaining units, without guessing.",
        )
    ),
    USAGE,
    Assistant(
        (
            "The meter shows {meter.units} units. How many more units should I assume this cycle?",
        )
    ),
)

SCHEMA = Schema(
    "consumer_subscription_usage_tier_projection",
    (
        Tool(
            "usage",
            ("usage_to_date", "cycle_meter"),
            (
                "Read measured units in the current cycle.",
                "Get current-cycle usage from the meter feed.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "plan",
            ("tier_terms", "read_usage_rates"),
            (
                "Read base and included units, mid rate through cutoff, and high rate above it. Prices in cents.",
                "Get progressive tier terms: base cents, included units, tier cutoff, and per-unit mid/high cents.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "price",
            ("price_tiers", "estimate_cycle_cost"),
            (
                "Price measured units now and with extra units; use extra=0 for current only. Returns cents.",
                "Apply progressive plan rates in cents to units used, then to used plus extra (zero for no projection).",
            ),
            (
                Parameter(("units", "metered_units")),
                Parameter(("plan", "tier_terms")),
                Parameter(("extra", "future_units")),
            ),
        ),
        Tool(
            "invoice",
            ("posted_cycle_subtotal", "billing_snapshot"),
            (
                "Read the independently posted subtotal to date, in cents.",
                "Look up the billing ledger's current-cycle subtotal in cents.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "verify",
            ("verify_subtotal", "reconcile_cycle_cost"),
            (
                "Compare estimated and posted cents; gap is estimate minus posted.",
                "Check whether the meter-based charge agrees with the billing subtotal.",
            ),
            (
                Parameter(("calculated", "estimate_cents")),
                Parameter(("posted", "billed_cents")),
            ),
        ),
    ),
    (
        Task(
            "to_date",
            (
                (
                    User(
                        (
                            "For {account}, compute the tier charge in cents for the units already on the meter. No usage projection.",
                            "Price current metered usage on {account}'s plan, in cents. Stick to what's been used.",
                            "What's the charge to date in cents from the meter and tier schedule for {account}, before any future usage?",
                        )
                    ),
                    USAGE,
                    PLAN,
                    CURRENT,
                    Assistant(
                        (
                            "The plan charges {cost.current} cents for the {meter.units} metered units to date.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "projection",
            (
                (
                    User(
                        (
                            "For {account}, give the tier charge now and the cycle estimate if I use exactly {extra} more units at the same rates. Use cents.",
                            "Show where {account} stands in cents today, and what the subtotal would be with {extra} additional units this cycle and no rate change.",
                            "Use {extra} extra units as my forecast for {account}; keep the tier terms fixed. Compare the projected cents with the meter-based charge to date.",
                        )
                    ),
                    USAGE,
                    PLAN,
                    Call(
                        "price",
                        save_as="cost",
                        units="{meter.units}",
                        plan="{plan}",
                        extra="{extra}",
                    ),
                    Assistant(
                        (
                            "To date: {cost.current} cents. With {extra} more units on the same plan: {cost.projected} cents.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "missing_forecast",
            (
                NEEDS_FORECAST,
                (
                    *NEEDS_FORECAST,
                    User(
                        (
                            "Assume another {extra} units at my current rates.",
                            "Use {extra} more units before the cycle ends. Keep the plan unchanged.",
                            "Project it with {extra} additional units and the same tier terms.",
                        )
                    ),
                    PLAN,
                    Call(
                        "price",
                        save_as="cost",
                        units="{meter.units}",
                        plan="{plan}",
                        extra="{extra}",
                    ),
                    Assistant(
                        (
                            "With {extra} more units, the projected cycle charge is {cost.projected} cents.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "terms_only",
            (
                (
                    User(
                        (
                            "Show the progressive tier terms for {account}, not a bill estimate.",
                            "What's the base charge, included usage, and each tier rate for {account}?",
                            "Read {account}'s plan schedule, including the unit count where the high rate kicks in.",
                        )
                    ),
                    PLAN,
                    Assistant(
                        (
                            "Plan terms (prices in cents): {plan}. Mid applies above included through cutoff; high applies after cutoff.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "posted_only",
            (
                (
                    User(
                        (
                            "What's the billing ledger's posted subtotal in cents for {account}? Don't estimate it from usage.",
                            "Show the amount actually posted to date for {account} in cents, not a forecast.",
                            "Look up the current-cycle billing snapshot for {account}; I just need the posted cents.",
                        )
                    ),
                    INVOICE,
                    Assistant(
                        ("The billing ledger shows {bill.cents} cents to date.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Audit {account}: does the charge from metered usage and tier terms agree with the posted subtotal to date?",
                            "Price {account}'s used units first, then reconcile your result with the independently posted cycle subtotal.",
                            "For {account}, compare the current meter-based cost (no extra units) with the billing ledger amount.",
                        )
                    ),
                    USAGE,
                    PLAN,
                    CURRENT,
                    INVOICE,
                    Call("verify", calculated="{cost.current}", posted="{bill.cents}"),
                    Assistant(
                        (
                            "Meter-based: {cost.current} cents; posted: {bill.cents} cents. They {result.status} (meter minus billing: {result.gap} cents).",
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
    "usage": (direct_case, _usage),
    "plan": (direct_case, _plan),
    "price": (direct_case, _price),
    "invoice": (direct_case, _invoice),
    "verify": (direct_case, _verify),
}
