"""Compare free-delivery thresholds on eligible amounts before and after discounts."""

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


def _fixtures():
    rng = Random(553918)
    orders = {}
    for ref, quote_ref in zip(
        rng.sample(range(100000, 999999), 1250),
        rng.sample(range(100000, 999999), 1250),
        strict=True,
    ):
        goods = rng.choice(("note pads", "gel pens", "envelopes", "bookmarks"))
        other = rng.choice(
            ("gift wrap", "sample cards", "custom labels", "refill tins")
        )
        gross = rng.randint(2400, 8900)
        discount = rng.randint(75, 1350)
        other_gross = rng.randint(150, 4200)
        other_discount = rng.randint(0, other_gross)
        eligibility = rng.choice(("excluded", "excluded", "included", "unclassified"))
        # Choose boundaries on both bases, independently of the delivery fee and recorded rule.
        before = gross + (other_gross if eligibility == "included" else 0)
        after = (
            gross
            - discount
            + (other_gross - other_discount if eligibility == "included" else 0)
        )
        threshold = rng.choice(
            (
                before,
                before + rng.randint(1, 180),
                after,
                after - rng.randint(1, 180),
                after + rng.randint(1, discount - 1),
            )
        )
        fee = rng.randint(330, 1090)
        recorded = None
        if eligibility != "unclassified":
            # Checkout independently persisted fees under its own freight table.
            checkout_threshold = threshold + rng.choice((0, rng.randint(1, 175)))
            checkout_fee = fee + rng.choice((0, 0, rng.randint(1, 120)))
            recorded = tuple(
                0 if basket >= checkout_threshold else checkout_fee
                for basket in (before, after)
            )
        orders[f"FT-{ref}"] = (
            f"F{quote_ref}",
            goods,
            gross,
            discount,
            other,
            other_gross,
            other_discount,
            eligibility,
            threshold,
            fee,
            recorded,
        )
    return orders


ORDERS = _fixtures()
TICKETS = {row[0]: row for row in ORDERS.values() if row[7] != "unclassified"}


def _merchandise(order):
    _, goods, gross, discount, other, other_gross, other_discount, eligibility, *_ = (
        ORDERS[order]
    )
    return {
        "lines_cents": f"{goods}: {gross} less {discount}, included; "
        f"{other}: {other_gross} less {other_discount}, {eligibility}"
    }


def _rule(order):
    *_, threshold, fee, _ = ORDERS[order]
    return {"free_at_or_above_cents": threshold, "otherwise_cents": fee}


def _subtotals(row, include_other):
    _, _, gross, discount, _, other_gross, other_discount, *_ = row
    if include_other:
        gross += other_gross
        discount += other_discount
    return gross, gross - discount


def _delivery(subtotal, threshold, fee):
    return 0 if subtotal >= threshold else fee


def _conditional(excluded, included):
    if excluded == included:
        return f"{excluded} cents either way"
    return f"{excluded} cents if excluded, {included} cents if included"


def _basis(order):
    row = ORDERS[order]
    ticket = row[0]
    basis = {
        **_merchandise(order),
        **_rule(order),
        "quote_ref": ticket if ticket in TICKETS else "unavailable",
    }
    if ticket not in TICKETS:
        threshold, fee = row[8:10]
        excluded, included = _subtotals(row, False), _subtotals(row, True)
        for timing, left, right in zip(
            ("before", "after"), excluded, included, strict=True
        ):
            basis[f"{timing}_basis"] = _conditional(left, right)
            basis[f"{timing}_delivery"] = _conditional(
                _delivery(left, threshold, fee), _delivery(right, threshold, fee)
            )
    return basis


def _quote(quote_ref):
    row = TICKETS[quote_ref]
    eligibility, threshold, fee = row[7:10]
    gross, net = _subtotals(row, eligibility == "included")
    pre_fee, post_fee = (
        _delivery(subtotal, threshold, fee) for subtotal in (gross, net)
    )
    return {
        "basis_cents": f"{gross} before; {net} after",
        "delivery_cents": f"{pre_fee} before; {post_fee} after",
    }


def _checkout(order):
    pre, post = ORDERS[order][-1]
    return {"delivery_cents": f"{pre} before; {post} after"}


def _cases(rng, count, *, kind=None):
    pool = []
    for order, row in ORDERS.items():
        eligibility, threshold, _, recorded = row[7:]
        if eligibility == "unclassified":
            status, comparison = "unknown", ""
        else:
            pre, post = _subtotals(row, eligibility == "included")
            status = (
                "both"
                if post >= threshold
                else "before_only"
                if pre >= threshold
                else "neither"
            )
            comparison = (
                "match"
                if _quote(row[0])["delivery_cents"]
                == _checkout(order)["delivery_cents"]
                else "differ"
            )
        if kind is None or kind == status or kind == "verify" and recorded is not None:
            pool.append({"order": order, "comparison": comparison})
    yield from (
        rng.sample(pool, count) if len(pool) >= count else rng.choices(pool, k=count)
    )


ORDER = Parameter(("order", "basket_ref"))
TICKET = Parameter(("quote_ref", "eligibility_ref"))
BASIS = Call("basis", save_as="basis", order="{order}")
QUOTE = Call("quote", save_as="quote", quote_ref="{basis.quote_ref}")
COMPARE = User(
    (
        "Quote delivery for {order} under both before- and after-discount thresholds. Show both qualifying subtotals.",
        "For {order}, compare free delivery on the eligible basket before and after discounts. I only need a quote.",
        "Would basing the shipping cutoff on pre-discount versus net eligible spend change delivery for {order}? Show both bases and fees.",
    )
)
BREAKDOWN = (
    "Eligible cents: {quote.basis_cents}. Delivery cents: {quote.delivery_cents}."
)


def _task(task_id, user, calls, answer, kind=None):
    return Task(
        task_id, ((user, *calls, Assistant((answer,))),), partial(_cases, kind=kind)
    )


SCHEMA = Schema(
    "stationery_order_threshold_after_discount",
    (
        Tool(
            "basis",
            ("read_delivery_basis", "get_threshold_inputs"),
            (
                "Read line eligibility, discounts and delivery terms together.",
                "Get the qualifying basket evidence and quote reference.",
            ),
            (ORDER,),
        ),
        Tool(
            "quote",
            ("quote_both_thresholds", "price_gross_and_net_delivery"),
            (
                "Quote both delivery bases from a complete basket reference.",
                "Calculate pre- and post-discount delivery fees without ordering.",
            ),
            (TICKET,),
        ),
        Tool(
            "lines",
            ("read_eligibility_lines", "get_discounted_categories"),
            (
                "Show eligibility and discounts by basket line.",
                "Inspect category exclusions and line discounts only.",
            ),
            (ORDER,),
        ),
        Tool(
            "rule",
            ("read_freight_schedule", "get_delivery_cutoff"),
            (
                "Read the inclusive free-delivery cutoff and standard charge.",
                "Show the delivery rate card without pricing the basket.",
            ),
            (ORDER,),
        ),
        Tool(
            "checkout",
            ("read_saved_freight", "get_checkout_delivery_record"),
            (
                "Read the independent checkout comparison saved for an order.",
                "Retrieve both recorded freight fees without recalculating.",
            ),
            (ORDER,),
        ),
    ),
    (
        *(
            _task(kind, COMPARE, (BASIS, QUOTE), BREAKDOWN, kind)
            for kind in ("both", "before_only", "neither")
        ),
        _task(
            "unknown_category",
            COMPARE,
            (BASIS,),
            "One line's eligibility is unknown. Before discount: eligible subtotal {basis.before_basis}; delivery "
            "{basis.before_delivery}. After discount: eligible subtotal {basis.after_basis}; delivery {basis.after_delivery}.",
            "unknown",
        ),
        _task(
            "category_and_discounts",
            User(
                (
                    "Which lines of {order} count toward delivery and what discount is on each? No quote.",
                    "Read the eligibility and discount breakdown for {order}, not the freight charge.",
                    "For {order}, show included and excluded lines alongside their discounts.",
                )
            ),
            (Call("lines", order="{order}"),),
            "Amounts in cents: {result.lines_cents}.",
        ),
        _task(
            "delivery_schedule",
            User(
                (
                    "What's the free-delivery cutoff and standard fee on {order}? Don't price the basket.",
                    "Read the delivery price schedule for {order}. Does the exact threshold qualify?",
                    "For {order}, show the threshold for free delivery and the below-threshold rate.",
                )
            ),
            (Call("rule", order="{order}"),),
            "Delivery is free at {result.free_at_or_above_cents} cents of eligible spend or more; below that it's {result.otherwise_cents} cents.",
        ),
        _task(
            "verify_checkout",
            User(
                (
                    "Freshly quote both delivery methods for {order} and compare their fees with the saved checkout figures.",
                    "For {order}, verify the saved pre- and post-discount delivery fees against a new quote.",
                    "Compare checkout's recorded pair for {order} to a fresh before/after delivery quote.",
                )
            ),
            (BASIS, QUOTE, Call("checkout", save_as="checkout", order="{order}")),
            "Delivery cents: calculated {quote.delivery_cents}. Saved: {checkout.delivery_cents}. The pairs {comparison}.",
            "verify",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("basis", _basis),
        ("quote", _quote),
        ("lines", _merchandise),
        ("rule", _rule),
        ("checkout", _checkout),
    )
}
