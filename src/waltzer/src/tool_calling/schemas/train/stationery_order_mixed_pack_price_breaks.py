"""Find exact-quantity stationery pack mixes under all-units price breaks."""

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
    rng = Random(290817)
    orders = {}
    for ref, ticket in zip(
        rng.sample(range(100000, 999999), 1600),
        rng.sample(range(100000, 999999), 1600),
        strict=True,
    ):
        mode = rng.choice(
            (
                "mixed",
                "boundary",
                "small_wins",
                "tie",
                "separated_tie",
                "infeasible",
                "unknown",
                "unknown",
            )
        )
        small = rng.randint(3, 12)
        count = rng.randint(2, 7)
        price = rng.randint(125, 430)
        gap = rng.randint(15, 80)
        large = 2 * small
        parity = (
            rng.randint(0, 1)
            if mode in ("small_wins", "tie", "separated_tie")
            else int(mode != "boundary")
        )
        target = large * count + small * parity
        stock = (rng.randint(1, 8), count + rng.randint(0, 4))
        cut = count
        regular, sale = 2 * price + gap, 2 * price - gap
        if mode == "small_wins":
            low = rng.randrange(count)
            stock = (2 * (count - low) + parity, stock[1])
            sale = 2 * price + rng.randrange(low * gap // count + 1, gap)
        elif mode == "tie":
            tied = rng.randint(2, min(4, count))
            cut = count - tied + 1
            stock = (2 * (tied - 1) + parity + rng.randint(0, 3), stock[1])
            sale = 2 * price
        elif mode == "separated_tie":
            # A tier jump can tie the low-count endpoint without tying the mixes between.
            low = rng.randint(0, count - 2)
            stock = (2 * (count - low) + parity, stock[1])
            regular, sale = 2 * price + count * gap, 2 * price + low * gap
        elif mode == "infeasible":
            if rng.choice((True, False)):
                target += rng.randint(1, small - 1)
            else:
                stock = (1, count - 1)
        elif mode == "unknown":
            sale = None
            stock = (rng.choice((rng.randint(1, 2), rng.randint(3, 8))), stock[1])
        posted = None
        if mode in ("mixed", "boundary"):
            # A separate desk worksheet uses either its current rate or an older rate.
            desk_rate = 2 * price - gap + rng.choice((0, rng.randint(1, 30)))
            posted = count * desk_rate + (price if mode == "mixed" else 0)
        orders[f"MP-{ref}"] = (
            f"P{ticket}",
            target,
            small,
            large,
            stock,
            price,
            regular,
            cut,
            sale,
            posted,
        )
    return orders


ORDERS = _fixtures()
TICKETS = {row[0]: row for row in ORDERS.values() if row[8] is not None}


def _inputs(order):
    row = ORDERS[order]
    ticket, target, small, large, stock, price, regular, cut, sale, _ = row
    result = {
        "units": target,
        "pack_sizes": f"{small}/{large}",
        "caps_small/large": f"{stock[0]}/{stock[1]}",
        "small_cents": price,
        "large_all_units_cents": f"{regular}, from {cut}: {sale if sale is not None else 'unpublished'}",
        "quote_ref": ticket if sale is not None else "not available",
    }
    if sale is None:
        mixes = list(_exact_mixes(row))
        if len(mixes) == 1:
            little, big = mixes[0]
            result["sole_mix"] = f"{little} small + {big} large"
    return result


def _exact_mixes(row):
    _, target, small, large, stock, *_ = row
    for big in range(stock[1] + 1):
        little, remainder = divmod(target - big * large, small)
        if not remainder and 0 <= little <= stock[0]:
            yield little, big


def _quote(quote_ref):
    row = TICKETS[quote_ref]
    price, regular, cut, sale = row[5:9]
    options = [
        (little * price + big * (sale if big >= cut else regular), little, big)
        for little, big in _exact_mixes(row)
    ]
    if not options:
        return {"finding": "No available pack mix reaches the exact quantity."}
    best = min(cost for cost, _, _ in options)
    mixes = "; ".join(
        f"{a} small + {b} large" for cost, a, b in options if cost == best
    )
    return {"cents": best, "finding": f"{best} cents: {mixes}."}


def _stock(order):
    _, target, small, large, (a, b), *_ = ORDERS[order]
    return {
        "caps": f"{a} × {small}-unit and {b} × {large}-unit packs",
        "requested": target,
    }


def _tiers(order):
    _, _, small, large, _, price, regular, cut, sale, _ = ORDERS[order]
    rate = "unpublished" if sale is None else f"{sale} cents each"
    return {
        "rates": f"{small}-unit: {price} cents each. {large}-unit: {regular} cents each below {cut}; "
        f"from {cut} packs, {rate} for all large packs."
    }


def _desk(order):
    return {"cents": ORDERS[order][-1]}


def _cases(rng, count, *, kind=None):
    pool = []
    for order, (ref, _, _, _, _, _, _, _, sale, posted) in ORDERS.items():
        result = _quote(ref) if sale is not None else {}
        if sale is None:
            status = (
                "unknown_sole"
                if len(list(_exact_mixes(ORDERS[order]))) == 1
                else "unknown"
            )
        else:
            status = "priced" if "cents" in result else "infeasible"
        tied = ";" in result.get("finding", "")
        if (
            kind is None
            or kind == status
            and not tied
            or kind == "tie"
            and tied
            or kind == "verify"
            and posted is not None
        ):
            comparison = "agree" if posted == result.get("cents") else "differ"
            pool.append({"order": order, "comparison": comparison})
    yield from (
        rng.sample(pool, count) if len(pool) >= count else rng.choices(pool, k=count)
    )


ORDER = Parameter(("order", "draft_id"))
REF = Parameter(("quote_ref", "pack_input_ref"))
INPUTS = Call("inputs", save_as="inputs", order="{order}")
QUOTE = Call("quote", save_as="quote", quote_ref="{inputs.quote_ref}")
OPTIMIZE = User(
    (
        "Quote the cheapest in-stock pack mix for the exact quantity on {order}; list every tie.",
        "For {order}, find the lowest pack cost without overbuying. Include equally cheap mixes; don't buy.",
        "What does it cost to meet {order} exactly from the available packs? Quote all tied minima.",
    )
)


def _task(task_id, user, calls, answer, kind=None):
    return Task(
        task_id, ((user, *calls, Assistant((answer,))),), partial(_cases, kind=kind)
    )


SCHEMA = Schema(
    "stationery_order_mixed_pack_price_breaks",
    (
        Tool(
            "inputs",
            ("read_pack_order", "get_pack_basis"),
            (
                "Read the exact target, stock and tier evidence for an order.",
                "Get the order basis and any pack quote reference.",
            ),
            (ORDER,),
        ),
        Tool(
            "quote",
            ("quote_exact_mix", "price_pack_combinations"),
            (
                "Find all cheapest exact mixes using the supplied quote reference.",
                "Price exact pack counts against a verified input reference.",
            ),
            (REF,),
        ),
        Tool(
            "stock",
            ("read_pack_stock", "get_pack_caps"),
            (
                "Read available counts by pack size.",
                "Show pack inventory limits for this order.",
            ),
            (ORDER,),
        ),
        Tool(
            "tiers",
            ("read_pack_tiers", "show_pack_rates"),
            (
                "Read pack prices and inclusive tier cutoffs.",
                "Show the all-units price schedule, not a quote.",
            ),
            (ORDER,),
        ),
        Tool(
            "desk",
            ("read_desk_estimate", "get_saved_pack_price"),
            (
                "Read the independent desk estimate.",
                "Retrieve the stored desk price without recalculating it.",
            ),
            (ORDER,),
        ),
    ),
    (
        _task("minimum", OPTIMIZE, (INPUTS, QUOTE), "{quote.finding}", "priced"),
        _task(
            "tied_minimum",
            OPTIMIZE,
            (INPUTS, QUOTE),
            "Tied minimum: {quote.finding}",
            "tie",
        ),
        _task(
            "no_exact_mix", OPTIMIZE, (INPUTS, QUOTE), "{quote.finding}", "infeasible"
        ),
        _task(
            "unpublished_rate",
            OPTIMIZE,
            (INPUTS,),
            "The large-pack tier price is unpublished; I can't establish a cheapest mix.",
            "unknown",
        ),
        _task(
            "unpublished_sole_mix",
            OPTIMIZE,
            (INPUTS,),
            "The only in-stock exact mix is {inputs.sole_mix}. Its total is unknown because the large-pack tier price is unpublished.",
            "unknown_sole",
        ),
        _task(
            "stock_only",
            User(
                (
                    "What pack counts are in stock for {order}? No pricing.",
                    "Just show the pack inventory limits on {order}.",
                    "For {order}, list the available counts by pack size.",
                )
            ),
            (Call("stock", order="{order}"),),
            "Available: {result.caps}.",
        ),
        _task(
            "tier_schedule",
            User(
                (
                    "Show the rate card and tier breakpoint for {order}, not an optimized mix.",
                    "What per-pack rates apply on {order}, and at what count does the price change?",
                    "Read the pack price tiers for {order}; don't calculate the order price.",
                )
            ),
            (Call("tiers", order="{order}"),),
            "{result.rates}",
        ),
        _task(
            "verify_desk_price",
            User(
                (
                    "Requote the exact pack order {order} and compare the minimum with the desk estimate.",
                    "Check whether the saved desk total for {order} agrees with a fresh exact-mix quote.",
                    "Compare the independent desk estimate and the recalculated minimum for {order}.",
                )
            ),
            (INPUTS, QUOTE, Call("desk", save_as="desk", order="{order}")),
            "Exact minimum: {quote.cents} cents. Desk estimate: {desk.cents} cents. The amounts {comparison}.",
            "verify",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("inputs", _inputs),
        ("quote", _quote),
        ("stock", _stock),
        ("tiers", _tiers),
        ("desk", _desk),
    )
}
