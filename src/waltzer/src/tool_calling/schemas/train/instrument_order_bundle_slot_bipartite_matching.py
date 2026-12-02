"""Find one-to-one stand-adapter slot assignments without packing anything."""

from functools import partial
from itertools import permutations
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
    rng = Random(39041)
    orders = {}
    for order in map(str, rng.sample(range(1000, 10000), 420)):
        stock_ref = f"T{rng.randrange(10000, 99999)}"
        wide, narrow = rng.sample((12, 16, 20, 24, 28), 2)
        thread, other = rng.sample(("M4", "M5", "M6", "M8"), 2)
        a, b, c = rng.sample(tuple("ABCDEFGH"), 3)
        stock = {a: (wide, thread), b: (narrow, thread), c: (wide, other)}
        shape = rng.randrange(5)
        if shape == 0:
            slots = {"arm": (None, thread), "base": (wide, thread)}
        elif shape == 1:
            slots = {"arm": (None, thread), "base": (None, thread)}
        elif shape == 2:
            slots = {"arm": (wide, thread), "base": (wide, thread)}
        elif shape == 3:
            slots = {"arm": (None, other), "base": (narrow, other)}
        else:
            slots = {
                "arm": (wide, None),
                "base": (narrow, thread),
                "brace": (wide, thread),
            }
        slot_order = list(slots)
        rng.shuffle(slot_order)
        slots = {slot: slots[slot] for slot in slot_order}
        edges = _edges(slots, stock)
        # The draft clerk takes the first local fit without backtracking.
        remaining = rng.sample(list(stock), len(stock))
        pick = {}
        for slot, candidates in edges.items():
            chosen = next(
                (item for item in remaining if item in candidates), remaining[0]
            )
            pick[slot] = chosen
            remaining.remove(chosen)
        orders[order] = (stock_ref, slots, stock, pick)
    return orders


def _edges(slots, stock):
    return {
        slot: [
            item
            for item, (width, thread) in stock.items()
            if required_width in (None, width) and required_thread in (None, thread)
        ]
        for slot, (required_width, required_thread) in slots.items()
    }


def _assignments(edges):
    items = sorted({item for candidates in edges.values() for item in candidates})
    return [
        dict(zip(edges, assigned))
        for assigned in permutations(items, len(edges))
        if all(item in candidates for item, candidates in zip(assigned, edges.values()))
    ]


def _display(rows):
    return ", ".join(
        f"{key}={width or '*'}/{thread or '*'}" for key, (width, thread) in rows.items()
    )


ORDERS = _fixtures()


def _requirements(order):
    tray, slots, _, _ = ORDERS[order]
    return {"tray": tray, "slots": _display(slots)}


def _stock(order):
    return {"entries": _display(ORDERS[order][2])}


def _compatibility(order):
    _, slots, stock, _ = ORDERS[order]
    return {
        "edges": "; ".join(
            f"{slot}: {','.join(items) or 'none'}"
            for slot, items in _edges(slots, stock).items()
        )
    }


def _mapping(assignment):
    return ", ".join(f"{slot}={item}" for slot, item in sorted(assignment.items()))


def _match(order, tray):
    expected_tray, slots, stock, _ = ORDERS[order]
    if tray != expected_tray:
        return {"finding": "The tray is not bound to this order."}
    edges = _edges(slots, stock)
    solutions = _assignments(edges)
    if len(solutions) == 1:
        finding = f"Unique assignment: {_mapping(solutions[0])}."
    elif solutions:
        finding = f"Multiple assignments: {' or '.join(map(_mapping, solutions))}."
    elif missing := [slot for slot, items in edges.items() if not items]:
        finding = f"No assignment: {', '.join(missing)} has no compatible entry."
    else:
        finding = (
            "No assignment: the slots compete for too few distinct compatible entries."
        )
    return {"finding": finding}


def _card(order):
    return {"pick": _mapping(ORDERS[order][3])}


def _cases(rng, count, *, audit=False):
    for order in rng.sample(list(ORDERS), count):
        tray, slots, stock, card = ORDERS[order]
        if audit:
            solutions = _assignments(_edges(slots, stock))
            if card not in solutions:
                comparison = "The card is not a valid one-to-one assignment."
            elif len(solutions) == 1:
                comparison = "The card agrees with the unique valid assignment."
            else:
                comparison = "The card is valid but not uniquely supported."
            yield {"order": order, "comparison": comparison}
        else:
            yield {"order": order, "tray": tray}


def _task(name, prompts, calls, reply, *, audit=False):
    return Task(
        name,
        ((User(prompts), *calls, Assistant((reply,))),),
        partial(_cases, audit=audit),
    )


ORDER = Parameter(("order", "bundle_order"))
REQUIREMENTS = Call("requirements", save_as="sheet", order="{order}")
SCHEMA = Schema(
    "instrument_order_bundle_slot_bipartite_matching",
    tools=(
        Tool(
            "requirements",
            ("read_adapter_slots", "bundle_slot_sheet"),
            (
                "Read slot widths/threads and assigned tray; * means any.",
                "Get the bound tray and adapter requirements (mm/thread).",
            ),
            (ORDER,),
        ),
        Tool(
            "stock",
            ("list_tray_entries", "adapter_tray_stock"),
            (
                "List individual tray entries with width in mm and thread.",
                "Read actual adapter stock, one ID per physical piece.",
            ),
            (ORDER,),
        ),
        Tool(
            "compatibility",
            ("slot_candidate_map", "list_adapter_fits"),
            (
                "List eligible entry IDs per slot, ignoring competition.",
                "Show individual fits, not a simultaneous assignment.",
            ),
            (ORDER,),
        ),
        Tool(
            "match",
            ("solve_bundle_slots", "match_tray_adapters"),
            (
                "Find complete one-to-one assignments for a bound tray.",
                "Determine whether distinct entries can cover every slot.",
            ),
            (ORDER, Parameter(("tray", "bound_tray"))),
        ),
        Tool(
            "card",
            ("read_draft_pick_card", "bundle_proposal_card"),
            (
                "Read the independently transcribed proposed picks.",
                "Retrieve the draft slot-to-entry card; does not pack anything.",
            ),
            (ORDER,),
        ),
    ),
    tasks=(
        _task(
            "requirements",
            (
                "What adapter slots and tray does order {order} specify?",
                "Show me the requirement sheet for {order}.",
                "For {order}, list required widths and threads, not inventory.",
            ),
            (REQUIREMENTS,),
            "Tray {sheet.tray}; width/thread: {sheet.slots}. An asterisk means unrestricted.",
        ),
        _task(
            "inventory",
            (
                "Which individual adapters are actually in the tray for {order}?",
                "Read the physical adapter entries for order {order}.",
                "For {order}, list stock IDs and dimensions, not what the slots ask for.",
            ),
            (Call("stock", order="{order}"),),
            "Tray stock (mm/thread): {result.entries}.",
        ),
        _task(
            "individual_fits",
            (
                "For {order}, show each slot's fits independently.",
                "Which entry IDs qualify for each slot in {order}, before assigning any?",
                "Just give me the slot candidate lists for {order}; sharing a candidate is fine for this report.",
            ),
            (Call("compatibility", order="{order}"),),
            "Individual fits: {result.edges}. These are not picks.",
        ),
        _task(
            "assignment",
            (
                "Can tray {tray} fill all adapter slots of {order} with distinct pieces? Don't pack it.",
                "Resolve {order} against tray {tray}: unique, multiple, or impossible?",
                "For {order} and tray {tray}, find complete slot assignments without assigning any stock in the shop.",
            ),
            (Call("match", order="{order}", tray="{tray}"),),
            "{result.finding} Nothing was packed.",
        ),
        _task(
            "audit_proposal",
            (
                "Check the draft pick card for {order} against a full matching; don't pack anything.",
                "For order {order}, verify whether the proposed picks cover the slots with distinct compatible entries.",
                "Does the card for {order} hold up when checked against the assigned tray? Report only.",
            ),
            (
                REQUIREMENTS,
                Call("match", save_as="plan", order="{order}", tray="{sheet.tray}"),
                Call("card", order="{order}"),
            ),
            "{plan.finding} Draft: {result.pick}. {comparison}",
            audit=True,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "requirements": (direct_case, _requirements),
    "stock": (direct_case, _stock),
    "compatibility": (direct_case, _compatibility),
    "match": (direct_case, _match),
    "card": (direct_case, _card),
}
