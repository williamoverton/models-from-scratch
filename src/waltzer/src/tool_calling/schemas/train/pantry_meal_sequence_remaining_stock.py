"""Consume simulated stock in the requested meal order, stopping at the first block."""

from functools import partial
from itertools import combinations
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

OUTCOMES = ("fit", "first_blocked", "later_blocked", "disputed")
MEALS = (
    "Congee",
    "Chowder",
    "Gnocchi",
    "Curry",
    "Tacos",
    "Frittata",
    "Risotto",
    "Tamales",
    "Gratin",
)
SELECTIONS = tuple(
    group
    for size in (2, 3)
    for group in combinations(range(1, 6), size)
    if group[-1] - group[0] + 1 > size
)


def _walk(menu, stock, slots):
    remaining = list(stock)
    done = []
    for slot in slots:
        meal, quantities = menu[slot - 1]
        if any(cost > available for cost, available in zip(quantities, remaining)):
            return done, remaining, f"{slot} {meal}"
        remaining = [available - cost for cost, available in zip(quantities, remaining)]
        done.append(f"{slot} {meal}")
    return done, remaining, None


def _fixtures():
    rng = Random(644831)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 3 * 224 * len(OUTCOMES)))
    plans, permits, records = {}, {}, {}
    pools = {key: [] for key in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(224):
            plan, permit, receipt = (f"{next(refs):06x}" for _ in range(3))
            items = rng.sample(("corn", "beans", "rice", "oil", "stock", "peas"), 2)
            menu = [
                (name, (rng.randint(2, 15), rng.randint(2, 15)))
                for name in rng.sample(MEALS, 5)
            ]
            slots = rng.choice(SELECTIONS)
            length = (
                0
                if outcome == "first_blocked"
                else rng.randrange(1, len(slots))
                if outcome == "later_blocked"
                else len(slots)
            )
            counts = [
                sum(menu[s - 1][1][i] for s in slots[:length]) + rng.randint(0, 5)
                for i in range(2)
            ]
            if length < len(slots):
                cut = rng.randrange(2)
                counts[cut] = sum(
                    menu[s - 1][1][cut] for s in slots[:length]
                ) + rng.randrange(menu[slots[length] - 1][1][cut])
            plans[plan] = menu, items, counts, slots, permit
            if length == len(slots):
                done, _, _ = _walk(menu, counts, slots)
                permits[permit] = receipt, done
                records[receipt] = (
                    tuple(reversed(done)) if outcome == "disputed" else tuple(done)
                )
            pools[outcome].append(
                dict(
                    plan=plan,
                    slots=",".join(map(str, slots)),
                    receipt=receipt,
                    comparison="does not match" if outcome == "disputed" else "matches",
                )
            )
    return plans, permits, records, pools


PLANS, PERMITS, RECORDS, POOLS = _fixtures()


def _list(meals):
    return " > ".join(meals) or "none"


def _amounts(items, quantities):
    return ", ".join(f"{item} {n}" for item, n in zip(items, quantities))


def _menu(plan):
    menu, _, _, slots, _ = PLANS[plan]
    return {
        "scheduled": _list(f"{i} {meal}" for i, (meal, _) in enumerate(menu, 1)),
        "marked": ",".join(map(str, slots)),
    }


def _stock(plan):
    _, items, stock, _, _ = PLANS[plan]
    return {"available": _amounts(items, stock)}


def _preview(plan, slots):
    menu, items, stock, marked, permit = PLANS[plan]
    selection = tuple(map(int, slots.split(",")))
    if selection != tuple(sorted(set(selection))) or not all(
        1 <= slot <= len(menu) for slot in selection
    ):
        raise InvalidCombination("Not an ordered menu subsequence")
    done, remaining, blocked = _walk(menu, stock, selection)
    result = {
        "completed": _list(done),
        "remaining": _amounts(items, remaining),
        "used": _amounts(
            items, (before - after for before, after in zip(stock, remaining))
        ),
        "blocked": blocked or "none",
    }
    if blocked is None and selection == marked:
        result["approval"] = permit
    return result


def _save(approval):
    if approval not in PERMITS:
        raise InvalidCombination("No permission from a full preview")
    receipt, done = PERMITS[approval]
    return {"receipt": receipt, "reported": _list(done)}


def _record(receipt):
    return {"recorded": _list(RECORDS[receipt])}


def _cases(rng, count, *, outcome):
    return rng.sample(POOLS[outcome], count)


FILE = User(
    (
        "On plan {plan}, use only the marked slots in order. Save only if all fit, and read back any save; otherwise tell me where prep stops.",
        "Preview the marked meals on {plan} in order. File the run and verify it only if there's enough for the whole run; report the first block if not.",
        "For {plan}, take the marked subsequence, not the whole schedule. Save and verify if every marked meal fits; if not, show where it stops without saving.",
    )
)
PREVIEW = User(
    (
        "Preview slots {slots} in plan {plan}, in order. Stop at the first block, show usage and remaining stock, and don't save.",
        "Only simulate {plan} for slots {slots}. What gets used, what is left, and where does that run first stop? No changes.",
        "For {plan}, walk only {slots} in order. Report usage, remaining quantities and the first blocked meal if any. Preview only.",
    )
)
BALANCE = "Simulated use: {fit.used}. Left: {fit.remaining}."


def _authorized(outcome):
    trace = (
        FILE,
        Call("menu", plan="{plan}", save_as="menu"),
        Call("preview", plan="{plan}", slots="{menu.marked}", save_as="fit"),
    )
    if outcome in {"fit", "disputed"}:
        trace += (
            Call("save", approval="{fit.approval}", save_as="saved"),
            Call("record", receipt="{saved.receipt}", save_as="readback"),
            Assistant(
                (
                    "{saved.receipt} reports {saved.reported}. Readback shows {readback.recorded}; it {comparison} the reported order. "
                    + BALANCE,
                )
            ),
        )
    else:
        trace += (
            Assistant(
                (
                    "First blocked: {fit.blocked}. Completed before it: {fit.completed}. "
                    + BALANCE
                    + " Nothing saved.",
                )
            ),
        )
    return Task(f"conditional_{outcome}", (trace,), partial(_cases, outcome=outcome))


def _preview_task(outcome):
    return Task(
        f"preview_{outcome}",
        (
            (
                PREVIEW,
                Call("preview", plan="{plan}", slots="{slots}", save_as="fit"),
                Assistant(
                    (
                        "Completed: {fit.completed}. First blocked: {fit.blocked}. "
                        + BALANCE
                        + " Nothing saved.",
                    )
                ),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


PLAN = Parameter(("plan", "menu_board"))
SCHEMA = Schema(
    "pantry_meal_sequence_remaining_stock",
    (
        Tool(
            "menu",
            ("read_meal_schedule", "get_marked_slots"),
            (
                "Read the meal order and marked slots",
                "List a plan's schedule and saved selections",
            ),
            (PLAN,),
        ),
        Tool(
            "stock",
            ("read_opening_stock", "get_plan_inventory"),
            (
                "Read untouched stock before a meal run",
                "Look up the starting pantry quantities",
            ),
            (PLAN,),
        ),
        Tool(
            "preview",
            ("preview_meal_run", "trace_ordered_consumption"),
            (
                "Simulate comma-separated slots until blocked; return balances and any save approval",
                "Preview a slot subsequence in order and stop at the first shortage",
            ),
            (PLAN, Parameter(("slots", "ordered_positions"))),
        ),
        Tool(
            "save",
            ("save_approved_run", "file_complete_sequence"),
            (
                "Save a full marked run using preview approval",
                "File an eligible sequence by its preview token",
            ),
            (Parameter(("approval", "preview_key")),),
        ),
        Tool(
            "record",
            ("read_stored_sequence", "get_run_receipt"),
            (
                "Read actual stored order by receipt",
                "Look up the recorded meal order for a save",
            ),
            (Parameter(("receipt", "record_key")),),
        ),
    ),
    (
        *(_authorized(outcome) for outcome in OUTCOMES),
        *(
            _preview_task(outcome)
            for outcome in ("fit", "first_blocked", "later_blocked")
        ),
        Task(
            "stock_only",
            (
                (
                    User(
                        (
                            "What's the starting stock on {plan}?",
                            "Read the unspent pantry quantities for {plan}.",
                            "Show the opening inventory on {plan}, before cooking anything.",
                        )
                    ),
                    Call("stock", plan="{plan}"),
                    Assistant(("Opening stock: {result.available}.",)),
                ),
            ),
            partial(_cases, outcome="later_blocked"),
        ),
        Task(
            "schedule_only",
            (
                (
                    User(
                        (
                            "I'm still picking slots on {plan}; show the schedule and current marks. Don't save a run.",
                            "Before I decide what to cook from {plan}, read the current order and marked choices for me.",
                            "What is scheduled and already marked on {plan}? I'm not authorizing a run yet.",
                        )
                    ),
                    Call("menu", plan="{plan}"),
                    Assistant(
                        (
                            "Schedule: {result.scheduled}. Marked slots: {result.marked}. No run saved.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="fit"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "menu": (direct_case, _menu),
    "stock": (direct_case, _stock),
    "preview": (direct_case, _preview),
    "save": (direct_case, _save),
    "record": (direct_case, _record),
}
