"""Explain simulated household fees in waiver-then-discount order."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _households():
    rng = Random("household recreation carts")
    households = rng.sample(range(10000, 99999), 3600)
    baskets = rng.sample(range(10000, 99999), len(households))
    rows = {}
    for household, basket in zip(households, baskets):
        threshold = rng.choice((5000, 6000, 7500, 9000, 10000))
        waiver = rng.choice((500, 750, 1000, 1200))
        approved = rng.choice((True, False))
        coverage = rng.choice(("complete", "complete", "complete", "line missing"))
        rate = rng.choice((10, 15, 20, 25))
        net = threshold + rng.choice((-1000, -100, -1, 0, 1, 100, 500, 1000))
        eligible = net + (waiver if approved else 0)
        excluded = rng.choice((0, 500, 1200, 2500))
        # The display is based on its own earlier basket and approval snapshot.
        cached_eligible = eligible + rng.choice((-500, 0, 0, 0, 300, 1000))
        cached_approval = rng.choice((approved, approved, approved, not approved))
        cached_net = cached_eligible - (waiver if cached_approval else 0)
        cached_discount = cached_net * rate // 100 if cached_net >= threshold else 0
        displayed = cached_net + excluded - cached_discount
        rows[f"HH-{household}"] = (
            f"B-{basket}",
            threshold,
            rate,
            waiver,
            approved,
            coverage,
            eligible,
            excluded,
            displayed,
        )
    return rows


_HOUSEHOLDS = _households()
_BASKETS = {row[0]: row for row in _HOUSEHOLDS.values()}


def _amount(cents):
    return f"${cents // 100}.{cents % 100:02d}"


def _terms(household):
    _, threshold, rate, waiver, *_ = _HOUSEHOLDS[household]
    return {
        "threshold": _amount(threshold),
        "percent": str(rate),
        "waiver": _amount(waiver),
        "order": "Apply the approved waiver to eligible fees first. Test the inclusive threshold on that balance. "
        "Discount only that balance, rounding down to the cent; add excluded fees last.",
    }


def _cart(household):
    basket, _, _, _, approved, coverage, eligible, excluded, _ = _HOUSEHOLDS[household]
    return {
        "basket": basket,
        "eligible": _amount(eligible),
        "excluded": _amount(excluded),
        "waiver": "approved" if approved else "not approved",
        "coverage": coverage,
    }


def _estimate(household):
    return {"total": _amount(_HOUSEHOLDS[household][-1])}


def _quote(basket):
    _, threshold, rate, waiver, approved, coverage, eligible, excluded, _ = _BASKETS[
        basket
    ]
    if coverage != "complete":
        raise InvalidCombination
    waived = waiver if approved else 0
    net = eligible - waived
    qualified = net >= threshold
    discount = net * rate // 100 if qualified else 0
    return {
        "waived": _amount(waived),
        "basis": _amount(net),
        "threshold": _amount(threshold),
        "finding": "met" if qualified else "not met",
        "percent": str(rate),
        "discount": _amount(discount),
        "total": _amount(net + excluded - discount),
    }


def _compare(current, displayed):
    return {"finding": "matches" if current == displayed else "does not match"}


def _cases(coverage=None):
    candidates = [
        household
        for household, row in _HOUSEHOLDS.items()
        if coverage is None or row[5] == coverage
    ]

    def cases(rng, count):
        for household in rng.sample(candidates, count):
            yield {"household": household}

    return cases


_HOUSEHOLD = Parameter(("household", "household_ref"))
_TERMS = Call("terms", save_as="terms", household="{household}")
_CART = Call("cart", save_as="cart", household="{household}")
_QUOTE = Call("quote", save_as="quote", basket="{cart.basket}")
_SAVED = Call("estimate", save_as="saved", household="{household}")
_VERIFY = User(
    (
        "Pull the saved estimate for {household} first, then compare to a fresh quote.",
        "Start with {household}'s front-desk estimate. Verify its total against current fees.",
        "Read the displayed total for {household}, then check it against the calculation.",
    )
)
_MATH = User(
    (
        "Explain what {household} would owe: apply any approved waiver, check the household threshold, then show the discount. Don't check out.",
        "For {household}, walk me through waiver first, discount second. Quote the total only if the basket is complete; no payment.",
        "Can you price {household}'s complete basket without charging? Show how the waiver affects whether the discount kicks in.",
    )
)
_EXPLANATION = (
    "After the {quote.waived} waiver, eligible fees are {quote.basis}. The {quote.threshold} threshold is "
    "{quote.finding}; at the {quote.percent}% rate the discount is {quote.discount}. Add {cart.excluded} excluded fees and "
    "the quote is {quote.total}. No charge was made."
)


SCHEMA = Schema(
    "recreation_registration_household_discount_threshold",
    (
        Tool(
            "terms",
            ("household_discount_policy", "read_household_pricing"),
            (
                "Read the waiver amount, discount rate, threshold and calculation order.",
                "Find a household's pricing policy, including which balance the threshold tests.",
            ),
            (_HOUSEHOLD,),
        ),
        Tool(
            "cart",
            ("household_fee_lines", "inspect_recreation_basket"),
            (
                "Read the basket reference, fee subtotals, waiver approval and coverage.",
                "Check eligible and excluded fees, waiver approval and whether any basket line is missing.",
            ),
            (_HOUSEHOLD,),
        ),
        Tool(
            "estimate",
            ("read_saved_estimate", "get_posted_cart_quote"),
            (
                "Fetch the separately saved displayed total, without recalculating it.",
                "Read the existing front-desk estimate for the household.",
            ),
            (_HOUSEHOLD,),
        ),
        Tool(
            "quote",
            ("quote_household_total", "calculate_discount_order"),
            (
                "Price a complete basket waiver first and discount second; never charge.",
                "Calculate the eligible basis, threshold result, discount and total without checkout.",
            ),
            (Parameter(("basket", "basket_ref")),),
        ),
        Tool(
            "compare",
            ("compare_household_estimates", "audit_posted_cart_total"),
            (
                "Compare a freshly calculated total to the saved displayed total.",
                "Check whether the live quote agrees with the front-desk estimate.",
            ),
            (
                Parameter(("current", "calculated_total")),
                Parameter(("displayed", "saved_total")),
            ),
        ),
    ),
    (
        Task(
            "quote_complete_basket",
            ((_MATH, _CART, _QUOTE, Assistant((_EXPLANATION,))),),
            _cases("complete"),
        ),
        Task(
            "withhold_incomplete_quote",
            (
                (
                    _MATH,
                    _CART,
                    Assistant(
                        (
                            "A basket line is missing for {household}. I can't establish the "
                            "waiver-adjusted threshold or total. No charge was made.",
                        )
                    ),
                ),
            ),
            _cases("line missing"),
        ),
        Task(
            "terms_without_fees",
            (
                (
                    User(
                        (
                            "What's the waiver and discount policy for {household}? Don't look up its fees.",
                            "Read the threshold, waiver amount and order for {household}; no quote.",
                            "Which balance triggers the household discount for {household}, and at what rate?",
                        )
                    ),
                    _TERMS,
                    Assistant(
                        (
                            "Waiver: {terms.waiver}. Threshold: {terms.threshold}. "
                            "Discount rate: {terms.percent}%. {terms.order}",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "inspect_fee_lines",
            (
                (
                    User(
                        (
                            "Check {household}'s basket fee buckets and waiver approval, not the final total.",
                            "For {household}, list the eligible and excluded subtotals, approval and coverage.",
                            "Read the recorded fees and waiver status for {household}; don't price anything.",
                        )
                    ),
                    _CART,
                    Assistant(
                        (
                            "Eligible fees: {cart.eligible}; excluded fees: {cart.excluded}. "
                            "Waiver {cart.waiver}; basket coverage: {cart.coverage}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "verify_saved_estimate",
            (
                (
                    _VERIFY,
                    _SAVED,
                    _CART,
                    _QUOTE,
                    Call(
                        "compare",
                        save_as="audit",
                        current="{quote.total}",
                        displayed="{saved.total}",
                    ),
                    Assistant(
                        (
                            "The quote of {quote.total} {audit.finding} the saved {saved.total}. "
                            "No payment was taken.",
                        )
                    ),
                ),
            ),
            _cases("complete"),
        ),
        Task(
            "withhold_saved_verification",
            (
                (
                    _VERIFY,
                    _SAVED,
                    _CART,
                    Assistant(
                        (
                            "The saved estimate is {saved.total}, but a current fee line "
                            "is missing. I can't verify that total. No payment was taken.",
                        )
                    ),
                ),
            ),
            _cases("line missing"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "terms": (direct_case, _terms),
    "cart": (direct_case, _cart),
    "estimate": (direct_case, _estimate),
    "quote": (direct_case, _quote),
    "compare": (direct_case, _compare),
}
