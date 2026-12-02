"""Resolve case fittings by intersecting model, width and finish within a bound shortlist."""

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
    rng = Random(39043)
    orders = {}
    for order in map(str, rng.sample(range(1000, 9999), 450)):
        model, other_model = rng.sample(
            ("Lark", "Pipit", "Wren", "Rook", "Kite", "Swift"), 2
        )
        size, other_size = rng.sample((14, 16, 18, 20, 22, 24), 2)
        finish, other_finish = rng.sample(
            ("satin", "gloss", "black", "nickel", "brass"), 2
        )
        ids = rng.sample(tuple("ABCDEFGHKLMN"), 6)
        specs = [
            (model, size, other_finish),
            (model, other_size, finish),
            (other_model, size, finish),
        ]
        exact = (model, size, finish)
        specs.extend([exact] * rng.choice((0, 1, 1, 2)))
        rows = list(zip(ids, specs))
        rng.shuffle(rows)
        key = f"S{rng.randrange(10000, 99999)}"
        outside = ids[-1]  # Same three attributes, but on a different supplier list.
        pick = rng.choice([*dict(rows), outside])
        orders[order] = (key, exact, dict(rows), outside, pick)
    return orders


ORDERS = _fixtures()


def _order_spec(order):
    _, (model, size, finish), _, _, _ = ORDERS[order]
    return {"model": model, "mm": size, "finish": finish}


def _shortlist(order):
    bound_set, _, rows, _, _ = ORDERS[order]
    return {"set": bound_set, "ids": ",".join(rows)}


def _catalog(order):
    _, exact, rows, outside, _ = ORDERS[order]
    listed = "; ".join(
        f"{item}={model}/{size}/{finish}"
        for item, (model, size, finish) in rows.items()
    )
    model, size, finish = exact
    return {"bound": listed, "outside": f"{outside}={model}/{size}/{finish}"}


def _find(rows, spec):
    return sorted(item for item, attributes in rows.items() if attributes == spec)


def _resolve(order, bound_set):
    expected_set, exact, rows, _, _ = ORDERS[order]
    if expected_set != bound_set:
        return {"finding": "That candidate set is not bound to this order."}
    if hits := _find(rows, exact):
        finding = (
            f"Only {hits[0]} matches all three."
            if len(hits) == 1
            else f"{', '.join(hits)} both match all three; there is no unique variant."
        )
    else:
        finding = "No entry in the bound set matches all three."
    model, size, finish = exact
    return {"finding": finding, "required": f"{model}/{size}/{finish}"}


def _proposal(order):
    return {"item": ORDERS[order][4]}


def _cases(rng, count, *, audit=False):
    for order in rng.sample(list(ORDERS), count):
        bound_set, exact, rows, _, pick = ORDERS[order]
        case = {"order": order, "bound_set": bound_set}
        if audit:
            hits = _find(rows, exact)
            if pick not in rows:
                finding = "The proposed item is outside the bound set, even though its attributes match."
            elif pick not in hits:
                model, size, finish = rows[pick]
                finding = f"Reject it: its listed spec is {model}/{size}/{finish}, not the requested combination."
            elif len(hits) == 1:
                finding = "The proposed item is the unique exact match."
            else:
                finding = "The proposed item is an exact match but not the only one."
            case["audit_finding"] = finding
        yield case


def _task(name, prompts, calls, reply, *, audit=False):
    return Task(
        name,
        ((User(prompts), *calls, Assistant((reply,))),),
        partial(_cases, audit=audit),
    )


ORDER = Parameter(("order", "fitting_order"))
SHORTLIST = Call("shortlist", save_as="shortlist", order="{order}")
SCHEMA = Schema(
    "instrument_order_accessory_variant_cross_attribute",
    tools=(
        Tool(
            "spec",
            ("read_fitting_spec", "order_variant_requirements"),
            (
                "Read the requested model, width and finish.",
                "Show the order line's three required fitting attributes.",
            ),
            (ORDER,),
        ),
        Tool(
            "shortlist",
            ("read_bound_shortlist", "fitting_candidate_set"),
            (
                "Read the order's bound set reference and member IDs.",
                "List shortlisted fittings without checking their attributes.",
            ),
            (ORDER,),
        ),
        Tool(
            "catalog",
            ("list_fitting_specs", "fitting_supplier_comparison"),
            (
                "Read model/width/finish for listed fittings and a neighboring list entry.",
                "Show variant specs, separating bound stock from the other supplier.",
            ),
            (ORDER,),
        ),
        Tool(
            "resolve",
            ("match_fitting_variant", "resolve_bound_fitting"),
            (
                "Find all exact three-attribute matches within the bound set.",
                "Cross-match model, width and finish inside the supplied shortlist.",
            ),
            (ORDER, Parameter(("bound_set", "shortlist_ref"))),
        ),
        Tool(
            "proposal",
            ("read_proposed_fitting", "clerks_variant_pick"),
            (
                "Read the desk's independently entered fitting suggestion.",
                "Get the proposed ID without judging fit or membership.",
            ),
            (ORDER,),
        ),
    ),
    tasks=(
        _task(
            "needed_spec",
            (
                "What model, size and finish did order {order} request?",
                "Read the fitting specification for order {order}; don't shortlist anything.",
                "For {order}, just show the three requirements on the order line.",
            ),
            (Call("spec", order="{order}"),),
            "Required: {result.model}, {result.mm} mm, {result.finish}.",
        ),
        _task(
            "bound_members",
            (
                "Which fitting candidate set is bound to {order}, and what IDs belong to it?",
                "Read the shortlist membership for order {order}; no attribute matching yet.",
                "Give me the authorized candidate IDs and shortlist reference for {order}.",
            ),
            (SHORTLIST,),
            "Set {shortlist.set} contains {shortlist.ids}.",
        ),
        _task(
            "catalog_compare",
            (
                "Show the actual model/size/finish specs in the supplier comparison for {order}.",
                "For {order}, list the fittings on the bound supplier list and the neighboring entry separately.",
                "Read the variant comparison sheet for {order}, including the outside-list item.",
            ),
            (Call("catalog", order="{order}"),),
            "Model/mm/finish: {result.bound}. Outside list: {result.outside}.",
        ),
        _task(
            "exact_matches",
            (
                "Find exact model, width and finish matches for {order} within set {bound_set}.",
                "Is there one fitting for {order} in {bound_set}, or do several or none qualify?",
                "For order {order}, cross-check all three attributes in shortlist {bound_set}; don't choose a near match.",
            ),
            (Call("resolve", order="{order}", bound_set="{bound_set}"),),
            "{result.finding} No pick was recorded.",
        ),
        _task(
            "audit_proposal",
            (
                "Check the clerk's fitting pick for {order} against the order's actual shortlist and specification.",
                "For {order}, is the proposed fitting an exact, in-list match and is it unique? Report only.",
                "Audit the suggested variant for order {order}; do not substitute another supplier or record a pick.",
            ),
            (
                SHORTLIST,
                Call(
                    "resolve",
                    save_as="match",
                    order="{order}",
                    bound_set="{shortlist.set}",
                ),
                Call("proposal", order="{order}"),
                Call("catalog", save_as="catalog", order="{order}"),
            ),
            "Required: {match.required}. {match.finding} Proposed: {result.item}. {audit_finding}",
            audit=True,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "spec": (direct_case, _order_spec),
    "shortlist": (direct_case, _shortlist),
    "catalog": (direct_case, _catalog),
    "resolve": (direct_case, _resolve),
    "proposal": (direct_case, _proposal),
}
