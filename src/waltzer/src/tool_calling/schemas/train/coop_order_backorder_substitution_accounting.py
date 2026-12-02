"""Credit accepted substitute stock only under a scoped approval."""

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
    rng = random.Random(6821)
    orders, notes, approvals, offers, invoices, case_links = {}, {}, {}, {}, {}, {}
    products = (
        ("apple juice", "pear juice"),
        ("oat drink", "soy drink"),
        ("tomato puree", "strained tomatoes"),
        ("peach halves", "peach slices"),
        ("coconut milk", "coconut cream"),
    )
    for ids in zip(*(rng.sample(range(10000, 99999), 240) for _ in range(5))):
        order, note, approval, offer, invoice = (
            f"{prefix}-{key}" for prefix, key in zip("PRDFI", ids)
        )
        item, substitute = rng.choice(products)
        due = rng.randint(12, 38)
        original = rng.randint(0, due - 2)
        alternate = rng.randint(2, 12)
        ratio = rng.choice((1, 2, 3))
        state = rng.choice(("approved", "approved", "approved", "pending", "rejected"))
        scope = rng.choice((order, order, order, "unspecified", "different order"))
        scoped_item = rng.choice(
            (substitute, substitute, substitute, "unspecified", item)
        )
        limit = rng.randint(1, 14)
        claimed = max(0, alternate + rng.choice((0, 0, 0, -2, -1, 1, 2)))
        orders[order] = {"item": item, "ordered_units": due, "receipt": note}
        notes[note] = {
            "original_accepted": original,
            "substitute": substitute,
            "substitute_accepted": alternate,
            "decision": approval,
        }
        approvals[approval] = {
            "state": state,
            "order_scope": scope,
            "substitute_scope": scoped_item,
            "originals_per_sub": ratio,
            "max_subs": limit,
        }
        offers[offer] = {
            "originals_per_sub": rng.choice((1, 2, 3)),
            "status": "proposal only",
        }
        invoices[invoice] = {"claimed_sub_units": claimed, "receipt": note}
        case_links[invoice] = (order, offer)
    return orders, notes, approvals, offers, invoices, case_links


_ORDERS, _NOTES, _APPROVALS, _OFFERS, _INVOICES, _CASE_LINKS = _fixtures()


def _order(order):
    return _ORDERS[order]


def _receipt(receipt):
    return _NOTES[receipt]


def _decision(decision):
    return _APPROVALS[decision]


def _offer(offer):
    return _OFFERS[offer]


def _invoice(invoice):
    return _INVOICES[invoice]


def _cases(rng, count):
    for invoice in rng.sample(tuple(_INVOICES), count):
        order, offer = _CASE_LINKS[invoice]
        row = _ORDERS[order]
        receipt = row["receipt"]
        counts = _NOTES[receipt]
        decision = counts["decision"]
        ruling = _APPROVALS[decision]
        remaining = row["ordered_units"] - counts["original_accepted"]
        credit = 0
        if (
            ruling["state"] == "approved"
            and ruling["order_scope"] == order
            and ruling["substitute_scope"] == counts["substitute"]
        ):
            covered = min(counts["substitute_accepted"], ruling["max_subs"])
            credit = min(remaining, covered * ruling["originals_per_sub"])
            basis = (
                f"{covered} substitutes are covered at {ruling['originals_per_sub']}:1, "
                f"subject to the {remaining}-unit open balance."
            )
        elif ruling["state"] == "rejected":
            basis = "The substitution decision is rejected."
        elif ruling["state"] == "pending":
            basis = "The substitution decision is pending."
        else:
            basis = (
                "The approval does not establish scope for this order and substitute."
            )
        claim = _INVOICES[invoice]["claimed_sub_units"]
        comparison = (
            "The counts match."
            if claim == counts["substitute_accepted"]
            else "The counts disagree."
        )
        yield {
            "invoice": invoice,
            "receipt": receipt,
            "order": order,
            "decision": decision,
            "offer": offer,
            "basis": basis,
            "credit": credit,
            "open_units": remaining - credit,
            "comparison": comparison,
        }


ORDER = Parameter(("order", "purchase_ref"))
RECEIPT = Parameter(("receipt", "dock_note"))
DECISION = Parameter(("decision", "approval_ref"))
OFFER = Parameter(("offer", "supplier_proposal"))
INVOICE = Parameter(("invoice", "bill_ref"))

SIMULATIONS = {
    "order": (direct_case, _order),
    "receipt": (direct_case, _receipt),
    "decision": (direct_case, _decision),
    "offer": (direct_case, _offer),
    "invoice": (direct_case, _invoice),
}

SCHEMA = Schema(
    "coop_order_backorder_substitution_accounting",
    (
        Tool(
            "order",
            ("read_backorder_line", "open_short_order"),
            (
                "Read ordered units and the linked receipt.",
                "Get purchase quantity and receiving reference.",
            ),
            (ORDER,),
        ),
        Tool(
            "receipt",
            ("read_substitute_receipt", "get_accepted_counts"),
            (
                "Read accepted original and substitute counts.",
                "Find dock quantities and the substitution decision reference.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "decision",
            ("read_substitution_decision", "open_equivalence_approval"),
            (
                "Read approval state, scope, ratio and cap.",
                "Find what the signed substitution ruling covers.",
            ),
            (DECISION,),
        ),
        Tool(
            "offer",
            ("read_supplier_offer", "get_proposed_exchange"),
            (
                "Read a proposed exchange ratio, not approval.",
                "Find the vendor's unapproved equivalence proposal.",
            ),
            (OFFER,),
        ),
        Tool(
            "invoice",
            ("read_substitute_invoice", "get_billed_replacement"),
            (
                "Read billed substitute count and receipt link.",
                "Find the supplier's substitute quantity claim.",
            ),
            (INVOICE,),
        ),
    ),
    (
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "How much of {order} is still backordered after accepted substitutions? Read only.",
                            "Balance {order} in original units, but credit replacements only if the decision covers them.",
                            "For {order}, how many original units did the substitute cover and what remains? Don't post a receipt.",
                        )
                    ),
                    Call("order", order="{order}", save_as="purchase"),
                    Call("receipt", receipt="{purchase.receipt}", save_as="counts"),
                    Call("decision", decision="{counts.decision}", save_as="ruling"),
                    Assistant(
                        (
                            "{counts.original_accepted} original units accepted. {basis} Credit {credit} more original units; {open_units} remain open.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "accepted_stock",
            (
                (
                    User(
                        (
                            "What made it past receiving on {receipt}? Split originals and substitutes.",
                            "Give me only the accepted item counts from {receipt}, before any conversion.",
                            "How many originals and replacements did the dock take on {receipt}?",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "Receiving accepted {result.original_accepted} originals and {result.substitute_accepted} substitute units ({result.substitute}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "decision_scope",
            (
                (
                    User(
                        (
                            "What does {decision} say about status, scope, exchange ratio and cap?",
                            "Read the recorded substitution terms and decision status on {decision}.",
                            "Check {decision}: what's the disposition, which order does it cover, and on what terms?",
                        )
                    ),
                    Call("decision", decision="{decision}"),
                    Assistant(
                        (
                            "Decision: {result.state}. Scope: {result.order_scope}, substitute {result.substitute_scope}. Listed terms: {result.originals_per_sub} originals per substitute, up to {result.max_subs} substitutes.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "proposed_ratio",
            (
                (
                    User(
                        (
                            "What exchange ratio did the supplier suggest on {offer}?",
                            "Read the proposed original-to-substitute equivalence in {offer}; don't accept it.",
                            "Before we consider approval, tell me how many originals each substitute would cover under {offer}.",
                        )
                    ),
                    Call("offer", offer="{offer}"),
                    Assistant(
                        (
                            "The supplier proposes {result.originals_per_sub} original units per substitute. That's not an approval.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_supplier_claim",
            (
                (
                    User(
                        (
                            "Does the substitute count billed on {invoice} match the linked receiving note?",
                            "Cross-check {invoice} against accepted substitute units, not against equivalent originals.",
                            "Compare the claim on {invoice} with the dock's independent count of accepted replacements.",
                        )
                    ),
                    Call("invoice", invoice="{invoice}", save_as="bill"),
                    Call("receipt", receipt="{bill.receipt}", save_as="counts"),
                    Assistant(
                        (
                            "Invoice claims {bill.claimed_sub_units} substitutes; receiving accepted {counts.substitute_accepted}. {comparison}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
