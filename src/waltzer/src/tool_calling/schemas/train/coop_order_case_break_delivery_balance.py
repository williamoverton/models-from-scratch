"""Balance case-break deliveries using the pack size agreed on the order."""

import random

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
    rng = random.Random(7529)
    orders, docks, audits, catalog = {}, {}, {}, {}
    items = (
        "red lentils",
        "rolled oats",
        "brown rice",
        "white beans",
        "rye flour",
        "sesame crackers",
    )
    for item in items:
        catalog[item] = rng.choice((6, 8, 10, 12, 16, 24))
    for po, slip, check in zip(
        *(rng.sample(range(10000, 99999), 240) for _ in range(3))
    ):
        po, slip, check = f"PO-{po}", f"D-{slip}", f"A-{check}"
        item = rng.choice(items)
        cases = rng.randint(2, 8)
        pack = rng.choice((6, 8, 10, 12, 16, 24))
        accepted = cases * pack + rng.choice((0, -1, -pack, rng.randint(-pack + 1, -2)))
        quarantine = rng.choice((0, 1, 2, min(pack - 1, 5)))
        size_on_order = None if rng.random() < 0.27 else pack
        # The second count is a stand-alone inspection, not the dock tally read back.
        audited = max(0, accepted + rng.choice((0, 0, 0, -2, -1, 1, 3)))
        orders[po] = {
            "item": item,
            "cases": cases,
            "units_per_case": size_on_order,
            "dock_slip": slip,
        }
        docks[slip] = {
            "accepted": accepted,
            "quarantined": quarantine,
            "inspection": check,
        }
        audits[check] = audited
    return orders, docks, audits, catalog


_ORDERS, _DOCKS, _AUDITS, _CATALOG = _fixtures()


def _order(order):
    return _ORDERS[order]


def _dock(slip):
    return _DOCKS[slip]


def _inspection(audit):
    return {"accepted": _AUDITS[audit]}


def _catalog(item):
    return {"current_units_per_case": _CATALOG[item]}


def _pack(order):
    return {"units_per_case": _ORDERS[order]["units_per_case"]}


def _cases(rng, count):
    for order in rng.sample(tuple(_ORDERS), count):
        row = _ORDERS[order]
        slip = row["dock_slip"]
        dock = _DOCKS[slip]
        pack, cases, accepted = row["units_per_case"], row["cases"], dock["accepted"]
        inspected = _AUDITS[dock["inspection"]]
        if pack is None:
            balance = f"The order covers {cases} cases, but has no agreed pack size. Leave the unit balance unresolved."
            pack_note = "No pack size is recorded for this order."
        else:
            ordered = pack * cases
            difference = ordered - accepted
            balance = f"{cases} cases × {pack} = {ordered} ordered units: "
            balance += (
                f"{difference} units still due."
                if difference
                else "the order is fully covered."
            )
            pack_note = f"This order specifies {pack} units per case."
        verdict = (
            "They agree."
            if inspected == accepted
            else "They disagree; the accepted count is not verified."
        )
        if pack is None:
            pack_check = "The order has no conversion; today's catalog can't establish its agreed pack size."
        elif pack == _CATALOG[row["item"]]:
            pack_check = f"The order also specifies {pack} units per case."
        else:
            pack_check = f"The order specifies {pack} instead; use that for this order."
        yield {
            "order": order,
            "slip": slip,
            "item": row["item"],
            "balance": balance,
            "pack_note": pack_note,
            "verdict": verdict,
            "pack_check": pack_check,
        }


ORDER = Parameter(("order", "po_ref"))
SLIP = Parameter(("slip", "dock_ref"))
AUDIT = Parameter(("audit", "inspection_ref"))
ITEM = Parameter(("item", "product_name"))
DOCK = Call("dock", slip="{slip}", save_as="dock")
COUNTS = "Dock accepted {dock.accepted} units and quarantined {dock.quarantined}."

SIMULATIONS = {
    "order": (direct_case, _order),
    "dock": (direct_case, _dock),
    "inspection": (direct_case, _inspection),
    "catalog": (direct_case, _catalog),
    "pack": (direct_case, _pack),
}

SCHEMA = Schema(
    "coop_order_case_break_delivery_balance",
    (
        Tool(
            "order",
            ("read_purchase_line", "open_order_line"),
            (
                "Read ordered cases and its dock slip.",
                "Get purchase-line terms and the linked delivery.",
            ),
            (ORDER,),
        ),
        Tool(
            "dock",
            ("read_dock_split", "open_dock_tally"),
            (
                "Read accepted and quarantined units on a dock slip.",
                "Find the dock counts and linked inspection.",
            ),
            (SLIP,),
        ),
        Tool(
            "inspection",
            ("read_inspection_count", "find_signed_recount"),
            (
                "Read a separate signed count of accepted units.",
                "Get the inspector's independent accepted-unit tally.",
            ),
            (AUDIT,),
        ),
        Tool(
            "catalog",
            ("read_catalog_pack", "find_standard_carton"),
            (
                "Get the current catalog case size.",
                "Find units per case for today's item listing.",
            ),
            (ITEM,),
        ),
        Tool(
            "pack",
            ("read_contracted_pack", "find_po_conversion"),
            (
                "Get just the case size on the order.",
                "Look up order-specific units per case.",
            ),
            (ORDER,),
        ),
    ),
    (
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "What's still due on {order} after the attached case-break delivery? Don't post anything.",
                            "Reconcile {order} to its dock slip in units; count only accepted stock.",
                            "Can you balance the delivery for {order}? Keep any quarantined stock separate and don't change the order.",
                        )
                    ),
                    Call("order", order="{order}", save_as="purchase"),
                    Call("dock", slip="{purchase.dock_slip}", save_as="dock"),
                    Assistant((COUNTS + " {balance}",)),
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
                            "Does the accepted count on {slip} match its signed inspection?",
                            "Cross-check {slip}: dock accepted units versus the linked inspector tally.",
                            "Check the receiving number on {slip} against the inspection, not the quarantined stock.",
                        )
                    ),
                    DOCK,
                    Call("inspection", audit="{dock.inspection}", save_as="signed"),
                    Assistant(
                        (
                            "Dock accepted {dock.accepted}; inspection counted {signed.accepted}. {verdict}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dock_split",
            (
                (
                    User(
                        (
                            "How many units on {slip} were accepted versus quarantined?",
                            "Read the dock tally for {slip}; I only want the receiving split.",
                            "Show me what went through and what stayed in quarantine on {slip}.",
                        )
                    ),
                    DOCK,
                    Assistant((COUNTS,)),
                ),
            ),
            _cases,
        ),
        Task(
            "contract_pack",
            (
                (
                    User(
                        (
                            "Does {order} actually specify how many units are in each case?",
                            "Find the pack conversion agreed on {order}, not the catalog size.",
                            "I'm missing the units per case for {order}; just check the purchase terms.",
                        )
                    ),
                    Call("pack", order="{order}"),
                    Assistant(("{pack_note}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog_pack",
            (
                (
                    User(
                        (
                            "What's the catalog case size for {item} today?",
                            "For the next order, how many units come in the standard case of {item}?",
                            "Check the current item listing for {item}: units per carton, please.",
                        )
                    ),
                    Call("catalog", item="{item}"),
                    Assistant(
                        (
                            "The current catalog lists {result.current_units_per_case} units per case.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_pack_sources",
            (
                (
                    User(
                        (
                            "Compare the carton size on {order} with today's catalog for the ordered item.",
                            "Does the ordered pack on {order} match the current listing? Don't substitute today's size for missing terms.",
                            "For {order}, check both the agreed and current case sizes. Tell me which one applies.",
                        )
                    ),
                    Call("order", order="{order}", save_as="purchase"),
                    Call("catalog", item="{purchase.item}", save_as="listing"),
                    Assistant(
                        (
                            "Today's catalog lists {listing.current_units_per_case} units per case. {pack_check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
