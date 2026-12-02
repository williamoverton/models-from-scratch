"""Quote stationery personalization using the order's explicit setup grouping rules."""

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


DESIGNS = ("Fern", "Dune", "Wren", "Waves", "Dot", "Clay", "Comet", "Reed")
TEXTS = (
    "Studio North",
    "Oak Hall",
    "Malik",
    "Tess",
    "Luna Club",
    "Rowan",
    "June",
    "Carmen",
)


def _fixtures():
    rng = Random(487209)
    orders = {}
    for ref, ticket in zip(
        rng.sample(range(100000, 999999), 1400),
        rng.sample(range(100000, 999999), 1400),
        strict=True,
    ):
        a, b = rng.sample(DESIGNS, 2)
        text, extra, third = rng.sample(TEXTS, 3)
        variant = rng.choice(
            (text.upper(), text.lower(), f" {text} ", f" {text.upper()}")
        )
        cross_design = rng.choice((text, variant, extra))
        last = rng.choice((cross_design, text, variant, extra, third))
        rows = tuple(
            (design, label, rng.randint(2, 21))
            for design, label in ((a, text), (a, variant), (b, cross_design), (b, last))
        )
        mode = rng.choice(("exact", "normalized", "unspecified"))
        scope = rng.choice(("order", "design"))
        setup, imprint = rng.randint(180, 730), rng.randint(12, 65)
        proof = None
        if mode != "unspecified":
            # The separate printer estimate may still use the earlier text convention.
            proof_mode = rng.choice(
                (mode, mode, "exact" if mode == "normalized" else "normalized")
            )
            by_design = {}
            for design, label, _ in rows:
                bucket = by_design.setdefault(
                    design if scope == "design" else "all", set()
                )
                bucket.add(
                    label.strip().casefold() if proof_mode == "normalized" else label
                )
            proof = (
                sum(map(len, by_design.values())) * setup,
                sum(row[2] for row in rows) * imprint,
            )
        orders[f"PS-{ref}"] = (f"S{ticket}", rows, mode, scope, setup, imprint, proof)
    return orders


ORDERS = _fixtures()
TICKETS = {row[0]: row for row in ORDERS.values() if row[2] != "unspecified"}


def _lines(order):
    _, rows, *_ = ORDERS[order]
    return {
        "artwork": "; ".join(
            f'{design} "{label}" ×{qty}' for design, label, qty in rows
        )
    }


def _policy(order):
    _, _, mode, scope, setup, imprint, _ = ORDERS[order]
    comparison = {
        "exact": "literal text, preserving case and spaces",
        "normalized": "trim outer spaces and casefold",
        "unspecified": "case and whitespace handling not recorded",
    }[mode]
    return {
        "grouping": f"distinct text per {scope}; {comparison}",
        "setup_cents": setup,
        "imprint_cents_each": imprint,
    }


def _basis(order):
    ticket, rows, mode, _, _, imprint, _ = ORDERS[order]
    basis = {
        **_lines(order),
        **_policy(order),
        "quote_ref": ticket if mode != "unspecified" else "unavailable",
    }
    if mode == "unspecified":
        basis["units"] = sum(count for _, _, count in rows)
        basis["imprint_cents"] = basis["units"] * imprint
    return basis


def _calculate(quote_ref):
    _, rows, mode, scope, setup, imprint, _ = TICKETS[quote_ref]
    groups = set()
    units = 0
    for design, text, count in rows:
        if mode == "normalized":
            text = text.strip().casefold()
        groups.add((design, text) if scope == "design" else (text,))
        units += count
    setup_cost, imprint_cost = len(groups) * setup, units * imprint
    return {
        "groups": len(groups),
        "units": units,
        "setup_cents": setup_cost,
        "imprint_cents": imprint_cost,
        "total_cents": setup_cost + imprint_cost,
    }


def _printer(order):
    setup, imprint = ORDERS[order][-1]
    return {"setup_cents": setup, "imprint_cents": imprint}


def _cases(rng, count, *, kind=None):
    pool = []
    for order, (ticket, _, mode, scope, _, _, proof) in ORDERS.items():
        if (
            kind is None
            or kind == mode
            or kind == f"{mode}_{scope}"
            or kind == "verify"
            and proof is not None
        ):
            comparison = ""
            if kind == "verify":
                calc = _calculate(ticket)
                comparison = (
                    "agree"
                    if proof == (calc["setup_cents"], calc["imprint_cents"])
                    else "differ"
                )
            pool.append({"order": order, "comparison": comparison})
    yield from (
        rng.sample(pool, count) if len(pool) >= count else rng.choices(pool, k=count)
    )


ORDER = Parameter(("order", "draft_ref"))
REF = Parameter(("quote_ref", "setup_basis_ref"))
BASIS = Call("basis", save_as="basis", order="{order}")
CALCULATE = Call("calculate", save_as="quote", quote_ref="{basis.quote_ref}")
QUOTE = User(
    (
        "Quote the setup and per-piece personalization charges for {order} under its documented text policy. No changes.",
        "For {order}, count the distinct billable texts and give the setup, imprint and combined charge.",
        "Calculate the personalization breakdown for {order}; apply the draft's own text and design grouping rules.",
    )
)
BREAKDOWN = (
    "{quote.groups} setup groups: {quote.setup_cents} cents. {quote.units} imprints: "
    "{quote.imprint_cents} cents. Total: {quote.total_cents} cents."
)


def _task(task_id, user, calls, answer, kind=None):
    return Task(
        task_id, ((user, *calls, Assistant((answer,))),), partial(_cases, kind=kind)
    )


SCHEMA = Schema(
    "stationery_order_personalization_setup_allocation",
    (
        Tool(
            "basis",
            ("read_personalization_basis", "get_setup_quote_inputs"),
            (
                "Read the artwork rows and grouping policy with a quote reference if complete.",
                "Get text, setup rules and per-piece charge evidence together.",
            ),
            (ORDER,),
        ),
        Tool(
            "calculate",
            ("quote_personalization", "calculate_text_setup_charges"),
            (
                "Calculate setup and imprint costs from a complete quote reference.",
                "Compute distinct-text groups and per-item imprint charges without editing artwork.",
            ),
            (REF,),
        ),
        Tool(
            "lines",
            ("read_artwork_proof", "get_personalized_lines"),
            (
                "Read exact text, design and quantity in the draft proof.",
                "Inspect personalization text without normalizing it.",
            ),
            (ORDER,),
        ),
        Tool(
            "policy",
            ("read_setup_policy", "get_personalization_rates"),
            (
                "Read text equality, grouping scope and rates.",
                "Show setup and imprint terms without pricing the draft.",
            ),
            (ORDER,),
        ),
        Tool(
            "printer",
            ("read_saved_printer_quote", "get_printer_estimate"),
            (
                "Read the printer's independently saved setup and imprint charges.",
                "Retrieve the printer estimate without recomputing it.",
            ),
            (ORDER,),
        ),
    ),
    (
        *(
            _task(kind, QUOTE, (BASIS, CALCULATE), BREAKDOWN, kind)
            for kind in (
                "exact_order",
                "exact_design",
                "normalized_order",
                "normalized_design",
            )
        ),
        _task(
            "unknown_text_rule",
            QUOTE,
            (BASIS,),
            "{basis.units} imprints cost {basis.imprint_cents} cents. Please confirm case and outer-space handling; "
            "until then I can't quote the setup count, setup charge, or combined total.",
            "unspecified",
        ),
        _task(
            "artwork_proof",
            User(
                (
                    "Show the exact wording and quantities by design on {order}, including spaces and capitalization.",
                    "Read back the artwork proof on {order} unchanged. Don't calculate charges.",
                    "What text appears on each design in {order}, and how many pieces carry it?",
                )
            ),
            (Call("lines", order="{order}"),),
            "Proof: {result.artwork}.",
        ),
        _task(
            "grouping_rule",
            User(
                (
                    "Read the setup rates and grouping policy on {order}; don't calculate the charge.",
                    "For {order}, what counts as the same setup text? List the rates, not the total.",
                    "Show {order}'s exact setup terms and per-imprint price without quoting the draft.",
                )
            ),
            (Call("policy", order="{order}"),),
            "Setup grouping: {result.grouping}. Setup: {result.setup_cents} cents per group; imprint: {result.imprint_cents_each} cents each.",
        ),
        _task(
            "verify_printer_estimate",
            User(
                (
                    "Recalculate setup and imprint for {order} and compare both charges with the printer estimate.",
                    "Verify the printer's saved setup and imprint amounts on {order} using the draft's rules.",
                    "Do the independently saved printer charges on {order} match a fresh setup and imprint quote?",
                )
            ),
            (BASIS, CALCULATE, Call("printer", save_as="printer", order="{order}")),
            "Setup/imprint in cents: calculated {quote.setup_cents}/{quote.imprint_cents}; printer {printer.setup_cents}/{printer.imprint_cents}. They {comparison}.",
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
        ("policy", _policy),
        ("printer", _printer),
    )
}
