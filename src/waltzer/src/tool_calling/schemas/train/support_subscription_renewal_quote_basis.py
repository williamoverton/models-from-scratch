"""Compare draft quote economics without purchasing or assuming missing dates."""

from datetime import date, timedelta
from functools import partial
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


def _month(start, offset):
    index = start.year * 12 + start.month - 1 + offset
    return date(index // 12, index % 12 + 1, start.day)


def _total(rate, promo, start, months):
    begin, end = promo["from"], promo["through"]
    if begin is None or end is None:
        return None
    billed = (_month(start, month).isoformat() for month in range(months))
    credits = sum(begin <= day <= end for day in billed)
    return rate["setup"] + rate["monthly"] * months - promo["off"] * credits


def _build():
    rng = Random(17119)
    rates, promos, previews, cards = {}, {}, {}, {}
    pools = {"match": [], "conflict": [], "missing": []}
    for offset, number in enumerate(rng.sample(range(10000, 99999), 960)):
        pair = f"QT-{number}"
        promo_ref = f"PR-{rng.getrandbits(40):010x}"
        months = rng.randint(3, 8)
        start = date(2033, rng.randint(1, 11), rng.randint(2, 20))
        low = rng.randint(16, 46)
        high = low + rng.randint(3, 15)
        low_setup = rng.randint(0, 15)
        high_setup = low_setup + rng.randint(12, 80)
        prices = [
            {"setup": high_setup, "monthly": low},
            {"setup": low_setup, "monthly": high},
        ]
        rng.shuffle(prices)
        a, b = prices
        rates[pair] = {
            "promo": promo_ref,
            "start": start.isoformat(),
            "months": months,
            "a": a,
            "b": b,
        }
        windows = []
        captured = []
        for price in prices:
            first = rng.choice((0, 0, 1))
            last = rng.randint(first, months - 1)
            discount = rng.randint(3, min(price["monthly"], 18))
            captured.append(
                price["monthly"] * months
                + price["setup"]
                - discount * (last - first + 1)
            )
            windows.append(
                {
                    "off": discount,
                    "from": _month(start, first).isoformat(),
                    "through": (
                        _month(start, last + 1) - timedelta(days=1)
                    ).isoformat(),
                }
            )
        if offset % 4 == 0:
            # Full initial term, but the offer ends before renewal.
            idx = rng.randrange(2)
            window = windows[idx]
            window.update(
                {
                    "from": start.isoformat(),
                    "through": (_month(start, months) - timedelta(days=1)).isoformat(),
                }
            )
            price = prices[idx]
            captured[idx] = (
                price["monthly"] * months + price["setup"] - window["off"] * months
            )
        if offset % 3 == 2:
            idx = rng.randrange(2)
            edge = rng.choice(("from", "through"))
            windows[idx][edge] = None
            missing = f"quote {'AB'[idx]}'s discount {('start' if edge == 'from' else 'end')} date"
        else:
            missing = ""
        # Published preview is separate: a stale invoice preview can retain a now-waived setup item.
        if offset % 3 == 1:
            captured[rng.randrange(2)] += rng.randint(5, 25)
        promos[promo_ref] = dict(zip(("a", "b"), windows))
        previews[pair] = dict(zip(("a", "b"), captured))
        cards[pair] = {"a": a["monthly"], "b": b["monthly"]}
        expected_a = _total(a, windows[0], start, months)
        expected_b = _total(b, windows[1], start, months)
        outcome = (
            "missing"
            if missing
            else "match"
            if captured == [expected_a, expected_b]
            else "conflict"
        )
        partial_total = ""
        if missing:
            other = 1 - idx
            total = (expected_a, expected_b)[other]
            draft_check = (
                "matches the draft"
                if total == captured[other]
                else "does not match the draft"
            )
            partial_total = (
                f"Quote {'AB'[other]}'s initial total is ${total} and {draft_check}."
            )
        pools[outcome].append(
            {
                "pair": pair,
                "initial_a": expected_a,
                "initial_b": expected_b,
                "missing": missing,
                "partial_total": partial_total,
            }
        )
    return rates, promos, previews, cards, pools


RATES, PROMOS, PREVIEWS, CARDS, POOLS = _build()


def _rates(quote_pair):
    return RATES[quote_pair]


def _promos(promo_ref):
    return PROMOS[promo_ref]


def _preview(quote_pair):
    return PREVIEWS[quote_pair]


def _clock(quote_pair):
    return {
        "rule": "count monthly charge dates within the promo window, including either boundary"
    }


def _cards(quote_pair):
    return CARDS[quote_pair]


def _cases(rng, count, *, outcome=None):
    pool = (
        [case for group in POOLS.values() for case in group]
        if outcome is None
        else POOLS[outcome]
    )
    yield from rng.sample(pool, count)


def _task(task_id, prompt, steps, reply, outcome=None):
    return Task(
        task_id,
        ((prompt, *steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


PAIR = Parameter(("quote_pair", "comparison_ref"))
RATES_CALL = Call("rates", quote_pair="{pair}", save_as="terms")
PROMO_CALL = Call("promo", promo_ref="{terms.promo}", save_as="discount")
PREVIEW = Call("preview", quote_pair="{pair}", save_as="preview")
FULL = User(
    (
        "For {pair}, compare A and B's initial totals and regular monthly rates. Include setup and promos; check initial totals against the draft. Don't buy anything.",
        "Can you price the first term and renewal monthly rate for each quote in {pair}? Reconcile fees and dated discounts with the invoice preview; no order.",
        "Compare both quotes in {pair}: initial term after setup and temporary discounts, then monthly after promo. Check the draft totals and don't purchase.",
    )
)
MONTHLY = "Regular monthly: A ${terms.a.monthly}, B ${terms.b.monthly}."
INITIAL = " Initial {terms.months}-month totals: A ${initial_a}, B ${initial_b}, including setup and eligible discounts."

SCHEMA = Schema(
    id="support_subscription_renewal_quote_basis",
    tools=(
        Tool(
            "rates",
            ("read_quote_terms", "get_base_rates"),
            (
                "Read USD rates, one-time setup, first charge date, term months and promo ref.",
                "Fetch both quotes' setup, monthly rates and initial term dates in USD.",
            ),
            (PAIR,),
        ),
        Tool(
            "promo",
            ("read_promo_windows", "get_temporary_discounts"),
            (
                "Read USD reductions per charge within inclusive date windows.",
                "Fetch dated monthly discounts for A and B; dates include both endpoints.",
            ),
            (Parameter(("promo_ref", "promotion_sheet")),),
        ),
        Tool(
            "preview",
            ("read_invoice_preview", "get_draft_first_term"),
            (
                "Read independent draft invoice totals in USD for the initial term.",
                "Fetch the draft engine's first-term total for each quote.",
            ),
            (PAIR,),
        ),
        Tool(
            "clock",
            ("get_promo_date_rule", "read_discount_date_policy"),
            (
                "Explain which charge dates qualify for temporary discounts.",
                "Read the calendar convention for monthly promotional billing.",
            ),
            (PAIR,),
        ),
        Tool(
            "cards",
            ("get_advertised_prices", "read_quote_price_cards"),
            (
                "Read advertised regular monthly USD prices only.",
                "Fetch the monthly headline from each offer card.",
            ),
            (PAIR,),
        ),
    ),
    tasks=(
        _task(
            "matches_draft",
            FULL,
            (RATES_CALL, PROMO_CALL, PREVIEW),
            MONTHLY + INITIAL + " The draft totals match.",
            "match",
        ),
        _task(
            "draft_conflict",
            FULL,
            (RATES_CALL, PROMO_CALL, PREVIEW),
            MONTHLY
            + INITIAL
            + " The draft shows A ${preview.a} and B ${preview.b}; the comparison isn't verified.",
            "conflict",
        ),
        _task(
            "missing_promo_date",
            FULL,
            (RATES_CALL, PROMO_CALL, PREVIEW),
            MONTHLY
            + " {partial_total} I need {missing} to verify the other initial total.",
            "missing",
        ),
        _task(
            "draft_only",
            User(
                (
                    "What first-term invoice totals does the draft show for A and B in {pair}, without recalculating?",
                    "Just read the draft amounts on {pair}; I want what's printed, not what the math should be.",
                    "For {pair}, give the two initial-term preview totals exactly as recorded.",
                )
            ),
            (PREVIEW,),
            "The draft shows A ${preview.a} and B ${preview.b}.",
        ),
        _task(
            "date_convention",
            User(
                (
                    "For {pair}, what's the cutoff rule for a monthly charge on the last day of the promo?",
                    "Do the discount window's endpoints qualify in {pair}? Just check the date convention.",
                    "Which dates are used to apply monthly discounts in {pair}: do charges on the boundaries count?",
                )
            ),
            (Call("clock", quote_pair="{pair}", save_as="clock"),),
            "The rule is to {clock.rule}.",
        ),
        _task(
            "headline_prices",
            User(
                (
                    "What regular monthly prices are advertised on the cards for {pair}? Don't include first-term pricing.",
                    "Read the two monthly headline figures from the offer cards on {pair}, not the invoice preview.",
                    "For {pair}, give me the offer-card monthly prices for A and B only.",
                )
            ),
            (Call("cards", quote_pair="{pair}", save_as="cards"),),
            "Advertised monthly: A ${cards.a}, B ${cards.b}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("rates", _rates),
        ("promo", _promos),
        ("preview", _preview),
        ("clock", _clock),
        ("cards", _cards),
    )
}
