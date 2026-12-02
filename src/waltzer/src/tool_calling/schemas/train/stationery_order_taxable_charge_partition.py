"""Partition draft stationery charges and quote two fictional tax rounding methods."""

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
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


CLASSES = ("standard", "reduced", "exempt")


def _saved_worksheet(lines, standard, reduced):
    """Capture the independently calculated worksheet before the draft quote."""
    amounts = {category: [] for category in CLASSES}
    for _, cents, category in lines:
        amounts[category].append(cents)

    def rounded(cents, rate):
        return int(
            (Decimal(cents) * Decimal(rate) / 100).quantize(
                Decimal(1), rounding=ROUND_HALF_UP
            )
        )

    rates = (("standard", standard), ("reduced", reduced))
    return (
        sum(
            rounded(cents, rate)
            for category, rate in rates
            for cents in amounts[category]
        ),
        sum(rounded(sum(amounts[category]), rate) for category, rate in rates),
    )


def _fixtures():
    rng = Random(984731)
    orders = {}
    for ref, ticket in zip(
        rng.sample(range(100000, 999999), 1650),
        rng.sample(range(100000, 999999), 1650),
        strict=True,
    ):
        standard, reduced = rng.choice((5, 10, 25)), rng.choice((2, 3, 4))
        first = rng.choice(("memo pads", "labels", "pencils", "cards"))
        second = rng.choice(("markers", "clips", "tabs", "folders"))
        prices = [
            rng.randint(125, 2600),
            rng.randint(125, 2000),
            rng.randint(45, 460),
            rng.randint(130, 780),
        ]
        classes = [
            "standard",
            "standard" if rng.random() < 0.75 else rng.choice(CLASSES),
            rng.choice(CLASSES),
            rng.choice(CLASSES),
        ]
        if classes[1] == "standard" and rng.random() < 0.3:
            # Put both goods exactly on half-cent boundaries without fixing their prices.
            period = 100 // standard
            prices[:2] = [
                value // period * period + period // 2 for value in prices[:2]
            ]
        if rng.random() < 0.19:
            classes[rng.randrange(len(classes))] = "unclassified"
        lines = tuple(
            zip((first, second, "setup fee", "delivery"), prices, classes, strict=True)
        )
        worksheet = None
        if "unclassified" not in classes:
            # The stored worksheet sometimes used an older standard rate.
            desk_rate = standard + rng.choice((0, 0, 0, 1, 2))
            worksheet = _saved_worksheet(lines, desk_rate, reduced)
        orders[f"TX-{ref}"] = (f"T{ticket}", lines, standard, reduced, worksheet)
    return orders


ORDERS = _fixtures()
TICKETS = {
    row[0]: row for row in ORDERS.values() if all(line[2] in CLASSES for line in row[1])
}


def _lines(order):
    _, lines, *_ = ORDERS[order]
    return {
        "line_cents": "; ".join(
            f"{name} {cents} ({category})" for name, cents, category in lines
        )
    }


def _rules(order):
    _, _, standard, reduced, _ = ORDERS[order]
    return {
        "rates": f"standard {standard}%, reduced {reduced}%, exempt 0%",
        "rounding": "nearest cent, halves up; round each line or each taxable category subtotal",
    }


def _basis(order):
    ticket = ORDERS[order][0]
    return {
        **_lines(order),
        **_rules(order),
        "quote_ref": ticket if ticket in TICKETS else "unavailable",
    }


def _calculate(quote_ref):
    _, lines, standard, reduced, _ = TICKETS[quote_ref]
    rates = {"standard": standard, "reduced": reduced, "exempt": 0}
    by_class = Counter()
    per_line = 0
    for _, cents, category in lines:
        by_class[category] += cents
        per_line += (cents * rates[category] + 50) // 100
    per_subtotal = sum(
        (subtotal * rates[category] + 50) // 100
        for category, subtotal in by_class.items()
    )
    return {
        "partition_cents": "/".join(str(by_class[category]) for category in CLASSES),
        "line_tax_cents": per_line,
        "subtotal_tax_cents": per_subtotal,
    }


def _worksheet(order):
    line, subtotal = ORDERS[order][-1]
    return {"line_tax_cents": line, "subtotal_tax_cents": subtotal}


def _cases(rng, count, *, kind=None):
    pool = []
    for order, (ticket, lines, _, _, worksheet) in ORDERS.items():
        comparison = ""
        missing = next(
            (name for name, _, category in lines if category == "unclassified"), ""
        )
        if missing:
            status = "missing"
        else:
            quote = _calculate(ticket)
            taxes = (quote["line_tax_cents"], quote["subtotal_tax_cents"])
            status = "same_rounding" if taxes[0] == taxes[1] else "different_rounding"
            comparison = "agree" if taxes == worksheet else "differ"
        if kind is None or kind == status or kind == "verify" and not missing:
            pool.append({"order": order, "missing": missing, "comparison": comparison})
    yield from rng.sample(pool, count)


ORDER = Parameter(("order", "stationery_draft"))
REF = Parameter(("quote_ref", "classified_charge_ref"))
BASIS = Call("basis", save_as="basis", order="{order}")
QUOTE = Call("calculate", save_as="quote", quote_ref="{basis.quote_ref}")
TAX = User(
    (
        "Under the fictional rules on {order}, split the charges by tax class and quote line vs category-subtotal rounding.",
        "For {order}, quote both ways of rounding tax on the goods, fee and delivery. Show the class subtotals.",
        "How much fictional tax does {order} accrue rounding by line versus category subtotal? Include the charge partition; quote only.",
    )
)
BREAKDOWN = (
    "Standard/reduced/exempt amounts in cents: {quote.partition_cents}. Quoted tax: "
    "{quote.line_tax_cents} cents by line and {quote.subtotal_tax_cents} cents by category subtotal."
)


def _task(task_id, user, calls, answer, kind=None):
    return Task(
        task_id, ((user, *calls, Assistant((answer,))),), partial(_cases, kind=kind)
    )


SCHEMA = Schema(
    "stationery_order_taxable_charge_partition",
    (
        Tool(
            "basis",
            ("read_tax_basis", "get_draft_tax_inputs"),
            (
                "Read charges, tags and fictional tax rules with a reference if complete.",
                "Get the labeled charges and rounding terms together for an order.",
            ),
            (ORDER,),
        ),
        Tool(
            "calculate",
            ("quote_tax_rounding", "calculate_classified_tax"),
            (
                "Quote class totals and both rounding methods from a complete evidence reference.",
                "Calculate fictional tax by line and category subtotal without changing the draft.",
            ),
            (REF,),
        ),
        Tool(
            "lines",
            ("read_charge_classes", "get_tax_tags"),
            (
                "Read assigned classes and amounts for goods, fee and delivery.",
                "Inspect tax tags without calculating any tax.",
            ),
            (ORDER,),
        ),
        Tool(
            "rule",
            ("read_fictional_tax_rules", "get_tax_rounding_schedule"),
            (
                "Read the scenario's rates and rounding convention only.",
                "Show the fictional tax card without pricing an order.",
            ),
            (ORDER,),
        ),
        Tool(
            "worksheet",
            ("read_saved_tax_worksheet", "get_accounting_tax_record"),
            (
                "Read independent worksheet tax figures for both rounding methods.",
                "Retrieve the saved tax amounts, without recalculating them.",
            ),
            (ORDER,),
        ),
    ),
    (
        *(
            _task(kind, TAX, (BASIS, QUOTE), BREAKDOWN, kind)
            for kind in ("same_rounding", "different_rounding")
        ),
        _task(
            "missing_class",
            TAX,
            (BASIS,),
            "The {missing} charge has no tax class. I can't confirm the partition or either tax total without its classification.",
            "missing",
        ),
        _task(
            "charge_tags",
            User(
                (
                    "How are goods, setup and delivery tagged in {order}? No tax quote.",
                    "List every tax classification and charge amount on {order}; leave missing tags as missing.",
                    "Read the charge labels and their tax classes on {order}, without doing any rounding.",
                )
            ),
            (Call("lines", order="{order}"),),
            "Charges in cents: {result.line_cents}.",
        ),
        _task(
            "rounding_rule",
            User(
                (
                    "What fictional rates and rounding rules does {order} use? Don't price it.",
                    "Read {order}'s tax card only, including treatment of half cents.",
                    "For {order}, list the class rates and the two rounding conventions, not a quote.",
                )
            ),
            (Call("rule", order="{order}"),),
            "Rates: {result.rates}. Rounding: {result.rounding}.",
        ),
        _task(
            "verify_worksheet",
            User(
                (
                    "Requote the two fictional tax amounts for {order} and compare them with the saved worksheet.",
                    "Verify the worksheet's line and category-subtotal tax for {order} against a fresh quote.",
                    "Do the accounting tax figures on {order} match the two amounts recalculated under the draft's own rules?",
                )
            ),
            (BASIS, QUOTE, Call("worksheet", save_as="worksheet", order="{order}")),
            "Line/subtotal tax in cents: fresh {quote.line_tax_cents}/{quote.subtotal_tax_cents}; saved {worksheet.line_tax_cents}/{worksheet.subtotal_tax_cents}. They {comparison}.",
            "verify",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("basis", _basis),
        ("calculate", _calculate),
        ("lines", _lines),
        ("rule", _rules),
        ("worksheet", _worksheet),
    )
}
