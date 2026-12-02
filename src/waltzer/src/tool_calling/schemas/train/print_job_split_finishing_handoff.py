"""Stage split finishing handoffs for exactly the requested order lines."""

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


_PIECES = (
    "insert",
    "cover",
    "reply-card",
    "sleeve",
    "divider",
    "wrap",
    "menu",
    "flyer",
    "voucher",
    "tag",
    "folder",
    "band",
)
_FINISHES = (
    "round-corner",
    "cross-fold",
    "trim-only",
    "score-fold",
    "drill",
    "soft-touch",
    "perforate",
    "saddle-stitch",
)


def _records():
    """Generate shop tickets and press rosters separate from order quantities."""
    rng = Random(19319)
    masks = [mask for mask in range(4) for _ in range(210)]
    rng.shuffle(masks)
    tags = iter(rng.sample(range(0x10000, 0x100000), 5 * len(masks)))
    for mask in masks:
        order, handoff, *batches = [f"{next(tags):05X}" for _ in range(5)]
        items = rng.sample(_PIECES, 4)
        scope = tuple(sorted(rng.sample(items, 3)))
        units = {
            item: rng.randrange(2, 81) * rng.choice((25, 50, 100)) for item in items
        }
        finishes = dict(zip(items, rng.choices(_FINISHES, k=len(items))))
        press = dict(zip(items, rng.choices(batches, k=len(items))))
        # Make same-batch, same-finish, and exact-pair collisions all plausible.
        left, right = rng.sample(scope, 2)
        if rng.choice((True, False)):
            finishes[right] = finishes[left]
        if rng.choice((True, False)):
            press[right] = press[left]
        if mask & 1:
            finishes.pop(rng.choice(scope))
        if mask & 2:
            press.pop(rng.choice(scope))
        outside = next(item for item in items if item not in scope)
        if rng.choice((True, False)):
            finishes.pop(outside)
        if rng.choice((True, False)):
            press.pop(outside)
        yield order, (scope, units, finishes, press, handoff)


_ORDERS = dict(_records())


def _display(rows):
    """Render a compact mapping without inventing values for missing rows."""
    return ", ".join(f"{item}={value}" for item, value in sorted(rows.items()))


def _quantities(order):
    """Read ordered units by item."""
    return {"units": _display(_ORDERS[order][1])}


def _instructions(order):
    """Read assigned finishing instructions from the bindery ticket."""
    return {"assignments": _display(_ORDERS[order][2])}


def _press_log(order):
    """Read the actual press-batch assignments."""
    return {"batches": _display(_ORDERS[order][3])}


def _groups(items, units, finishes, press):
    """Encode each exact finish/batch group with its individual line quantities."""
    groups = {}
    for item in items:
        groups.setdefault((finishes[item], press[item]), {})[item] = units[item]
    return "; ".join(
        f"{finish}/{batch}: {_display(lines)}"
        for (finish, batch), lines in sorted(groups.items())
    )


def _stage(order, manifest):
    """Check the draft against its explicit line set and source records."""
    _, units, finishes, press, handoff = _ORDERS[order]
    try:
        lines = [
            line.split("=", 1)[0].strip()
            for group in manifest.split("; ")
            for line in group.split(": ", 1)[1].split(", ")
        ]
        expected = _groups(lines, units, finishes, press)
    except (IndexError, KeyError):
        return {"status": "refused", "handoff": "none"}
    if len(lines) != len(set(lines)) or manifest != expected:
        return {"status": "refused", "handoff": "none"}
    return {"status": "staged locally", "handoff": handoff}


def _cases(rng, count, *, branch=None):
    """Sample distinct orders based on gaps among the named items only."""
    eligible = []
    for order, (scope, units, finishes, press, _) in _ORDERS.items():
        no_finish = sorted(set(scope) - finishes.keys())
        no_press = sorted(set(scope) - press.keys())
        route = (bool(no_finish), bool(no_press))
        if branch is None or branch == route:
            eligible.append(
                {
                    "order": order,
                    "items": ", ".join(scope),
                    "manifest": _groups(scope, units, finishes, press)
                    if not any(route)
                    else "",
                    "no_finish": ", ".join(no_finish),
                    "no_press": ", ".join(no_press),
                }
            )
    return rng.sample(eligible, count)


ORDER = Parameter(("order", "job_ticket"))
QUANTITIES = Call("quantities", order="{order}", save_as="order_lines")
INSTRUCTIONS = Call("instructions", order="{order}", save_as="ticket")
PRESS = Call("press", order="{order}", save_as="press_log")
HANDOFF = User(
    (
        "Stage a local finishing handoff for {order}: only {items}. Keep each ordered quantity and group by actual finish and press batch. If any named item lacks either assignment, don't stage it or the others.",
        "For {order}, prepare the bindery handoff for {items} only. Use ticketed finishes and recorded press batches, with the ordered units per line. Stage nothing if a named line is unassigned.",
        "Split {order}'s handoff for {items} by assigned finishing instruction and press batch, preserving line counts. Make a local draft only if those items all have both assignments.",
    )
)


def _handoff_trace(branch):
    """Consult both assignment sources before creating an all-or-nothing draft."""
    steps = (HANDOFF, INSTRUCTIONS, PRESS)
    if branch == (True, True):
        return (
            *steps,
            Assistant(
                (
                    "No draft. Missing finishing instruction: {no_finish}. Missing press batch: {no_press}.",
                )
            ),
        )
    if branch[0]:
        return (
            *steps,
            Assistant(
                ("No draft. The finishing ticket has no assignment for {no_finish}.",)
            ),
        )
    if branch[1]:
        return (
            *steps,
            Assistant(
                ("No draft. The press log has no batch assignment for {no_press}.",)
            ),
        )
    return (
        *steps,
        QUANTITIES,
        Call("stage", order="{order}", manifest="{manifest}"),
        Assistant(
            ("Staged {result.handoff} locally: {manifest}. No other lines were added.",)
        ),
    )


SIMULATIONS = {
    "quantities": (direct_case, _quantities),
    "instructions": (direct_case, _instructions),
    "press": (direct_case, _press_log),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="print_job_split_finishing_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "quantities",
            ("read_order_quantities", "list_print_lines"),
            (
                "Read ordered units by item.",
                "Get order line counts, not finishing assignments.",
            ),
            (ORDER,),
        ),
        Tool(
            "instructions",
            ("read_finish_ticket", "list_bindery_assignments"),
            (
                "Read actual finishing instructions by item.",
                "List assigned finishes from the bindery ticket.",
            ),
            (ORDER,),
        ),
        Tool(
            "press",
            ("read_press_allocations", "item_press_batches"),
            (
                "Read recorded press batch by item.",
                "Get which press batch each assigned item came from.",
            ),
            (ORDER,),
        ),
        Tool(
            "stage",
            ("stage_finishing_handoff", "draft_bindery_transfer"),
            (
                "Stage finish/batch: item=units groups. Sort groups and items; separate groups with semicolons, items with commas.",
                "Save sorted finish/batch: item=units groups; use semicolons between groups and commas between sorted items.",
            ),
            (ORDER, Parameter(("manifest", "grouped_lines"))),
        ),
        Tool(
            "dispatch",
            ("send_finishing_handoff", "dispatch_bindery_manifest"),
            (
                "Send an existing handoff to the bindery.",
                "Dispatch a staged manifest to the finishing floor.",
            ),
            (Parameter(("handoff", "draft_ref")),),
        ),
    ),
    tasks=(
        *(
            Task(name, (_handoff_trace(branch),), partial(_cases, branch=branch))
            for name, branch in (
                ("stage_exact_groups", (False, False)),
                ("missing_finishing_assignment", (True, False)),
                ("missing_press_assignment", (False, True)),
                ("both_assignment_gaps", (True, True)),
            )
        ),
        Task(
            "read_order_counts",
            (
                (
                    User(
                        (
                            "What are the ordered quantities for the items on {order}?",
                            "Read the ordered unit counts for {order}; no bindery draft.",
                            "I need the line quantities on {order}, not a press or finish breakdown.",
                        )
                    ),
                    QUANTITIES,
                    Assistant(("Ordered units: {order_lines.units}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_assigned_finishes",
            (
                (
                    User(
                        (
                            "Which finishing instructions are actually assigned on {order}?",
                            "Read the bindery ticket for {order}. I just need its item-to-finish assignments.",
                            "Show current finish assignments on {order}; don't fill in blanks.",
                        )
                    ),
                    INSTRUCTIONS,
                    Assistant(
                        ("Recorded finishing assignments: {ticket.assignments}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_press_roster",
            (
                (
                    User(
                        (
                            "Which press batches did the items on {order} actually come from?",
                            "Show the press-batch roster for {order}, no finishing handoff.",
                            "I need the recorded item-to-batch mapping on {order}.",
                        )
                    ),
                    PRESS,
                    Assistant(("Recorded press batches: {press_log.batches}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
