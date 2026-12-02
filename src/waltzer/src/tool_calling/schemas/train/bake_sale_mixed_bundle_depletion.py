"""Reconcile single and mixed-box sales against fictional stock sheets."""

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


def _pair(text):
    return tuple(None if part == "?" else int(part) for part in text.split("/"))


def _show(values):
    return "/".join("?" if value is None else str(value) for value in values)


def _shift_columns(tallies):
    return zip(*map(_pair, tallies.split(",")), strict=True)


def _singles(tallies):
    return {
        "units": _show(
            sum(column) if None not in column else None
            for column in _shift_columns(tallies)
        )
    }


def _box_units(recipe, boxes):
    sold = None if boxes == "?" else int(boxes)
    return tuple(
        0
        if per_box == 0 or sold == 0
        else None
        if None in (per_box, sold)
        else per_box * sold
        for per_box in _pair(recipe)
    )


def _boxes(recipe, boxes):
    return {"units": _show(_box_units(recipe, boxes))}


def _balance(opening, tallies, recipe, boxes):
    left, statuses = [], []
    for start, shifts, mixed in zip(
        _pair(opening), _shift_columns(tallies), _box_units(recipe, boxes), strict=True
    ):
        minimum = sum(value for value in (*shifts, mixed) if value is not None)
        complete = None not in shifts and mixed is not None
        left.append(start - minimum if start is not None and complete else None)
        if start is not None and minimum > start:
            statuses.append("impossible")
        else:
            statuses.append("possible" if left[-1] is not None else "unknown")
    return {"left": _show(left), "status": "/".join(statuses)}


def _count(count_sheet):
    a, b = count_sheet.split(";")
    return {
        "counted": _show(
            (None if a == "blank" else int(a), None if b == "blank" else int(b))
        )
    }


def _compare(expected, stock_status, count_sheet):
    observed = _count(count_sheet)["counted"]
    findings = []
    for left, status, counted in zip(
        _pair(expected), stock_status.split("/"), _pair(observed), strict=True
    ):
        if status == "impossible":
            findings.append("impossible depletion")
        elif None in (left, counted):
            findings.append("unverified")
        else:
            findings.append("match" if left == counted else "mismatch")
    return {"counted": observed, "findings": "/".join(findings)}


def _cases(rng, count):
    for _ in range(count):
        items = rng.choice(
            ("brownie/scone", "cookie/tart", "muffin/biscuit", "blondie/flapjack")
        )
        first = [rng.randint(0, 9) for _ in range(2)]
        second = [rng.randint(0, 9) for _ in range(2)]
        recipe = [rng.randint(1, 4) for _ in range(2)]
        boxes = rng.randint(0, 8)
        taken = [
            a + b + n * boxes for a, b, n in zip(first, second, recipe, strict=True)
        ]
        remainder = [rng.randint(1, 19) for _ in range(2)]
        opening = [used + left for used, left in zip(taken, remainder, strict=True)]
        physical = remainder.copy()
        observed = rng.randrange(2)
        outcome = rng.randrange(3)
        if outcome == 1:
            physical[observed] += rng.choice((-1, 1, 2))
        elif outcome == 2:
            physical[observed] = "blank"
        lane = rng.randrange(2)
        issue = rng.randrange(8)
        if issue == 1 and taken[lane] > 0:
            opening[lane] = max(0, taken[lane] - rng.randint(1, 7))
        elif issue == 2:
            first[lane] = None
        elif issue == 3:
            boxes = "?"
        elif issue == 4:
            opening[lane] = None
        elif issue == 5:
            known = second[lane] + recipe[lane] * boxes
            if known == 0:
                second[lane] = known = rng.randint(1, 6)
            opening[lane] = rng.randrange(known)
            first[lane] = None
        elif issue == 6:
            opening = [
                a + b + left
                for a, b, left in zip(first, second, remainder, strict=True)
            ]
            boxes = 0
            recipe[lane] = None
        elif issue == 7:
            opening[lane] = first[lane] + second[lane] + remainder[lane]
            recipe[lane] = 0
            boxes = "?"
        yield dict(
            items=items,
            opening=_show(opening),
            tallies=f"{_show(first)},{_show(second)}",
            recipe=_show(recipe),
            boxes=str(boxes),
            count_sheet=";".join(map(str, physical)),
        )


ORDER = " Use {items} order; ? means unknown."
LEDGER = (
    " Opening {opening}; singles by shift {tallies}; each box {recipe}; boxes sold {boxes}."
    + ORDER
)
SHEET = " Count slip {count_sheet} (semicolon-separated; blank means unrecorded)."


def _prompts(*variants, evidence):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, variant, *params):
    return Tool(id_, (id_, alias), (desc, variant), tuple(Parameter(p) for p in params))


OPEN = ("opening", "start_stock")
TALLY = ("tallies", "shift_singles")
RECIPE = ("recipe", "per_box")
BOXES = ("boxes", "sold_boxes")
SHEET_PARAM = ("count_sheet", "count_slip")
TOOLS = (
    _tool(
        "sum_singles",
        "tally_loose_sales",
        "Sum loose units across shifts.",
        "Add per-item single sales.",
        TALLY,
    ),
    _tool(
        "expand_boxes",
        "box_ingredient_use",
        "Multiply box contents by boxes sold.",
        "Count units used by mixed boxes.",
        RECIPE,
        BOXES,
    ),
    _tool(
        "project_stock",
        "reconcile_depletion",
        "Subtract singles and box use from opening stock.",
        "Find per-item balances and impossible or unknown depletion.",
        OPEN,
        TALLY,
        RECIPE,
        BOXES,
    ),
    _tool(
        "read_count",
        "transcribe_stock_slip",
        "Read physical closing counts, preserving blanks.",
        "Extract observed stock without estimating.",
        SHEET_PARAM,
    ),
    _tool(
        "check_count",
        "compare_with_stocktake",
        "Compare projected balances and feasibility with a count slip.",
        "Check stocktake against projected stock and impossible depletion flags.",
        ("expected", "projected_left"),
        ("stock_status", "depletion_status"),
        SHEET_PARAM,
    ),
)

BALANCE = Call(
    "project_stock",
    opening="{opening}",
    tallies="{tallies}",
    recipe="{recipe}",
    boxes="{boxes}",
)
SCHEMA = Schema(
    "bake_sale_mixed_bundle_depletion",
    TOOLS,
    (
        Task(
            "singles",
            (
                (
                    _prompts(
                        "Add up just the loose sales.",
                        "What's our single-unit sales tally, excluding boxes?",
                        "Give me units sold separately, across both shifts.",
                        evidence=" Shift singles {tallies}." + ORDER,
                    ),
                    Call("sum_singles", tallies="{tallies}"),
                    Assistant(("Singles sold ({items}): {result.units}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "box_use",
            (
                (
                    _prompts(
                        "How many pieces went into sold boxes?",
                        "Count only the units used by the mixed packs.",
                        "Expand the box sales into item quantities, no loose sales.",
                        evidence=" Each box {recipe}; boxes sold {boxes}." + ORDER,
                    ),
                    Call("expand_boxes", recipe="{recipe}", boxes="{boxes}"),
                    Assistant(("Box depletion ({items}): {result.units}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "balance",
            (
                (
                    _prompts(
                        "Work out the closing balance from sales.",
                        "Subtract both kinds of sale and flag any impossible or unknown balance.",
                        "What should be left by item? Keep any shortages visible.",
                        evidence=LEDGER,
                    ),
                    BALANCE,
                    Assistant(
                        (
                            "Projected left ({items}): {result.left}; {result.status}, respectively.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_only",
            (
                (
                    _prompts(
                        "Read the physical counts before anyone proposes a stock adjustment.",
                        "I haven't signed off an adjustment. What does the count slip actually record?",
                        "Give me the stocktake as written; don't fill in blanks or change the sheet.",
                        evidence=SHEET + ORDER,
                    ),
                    Call("read_count", count_sheet="{count_sheet}"),
                    Assistant(
                        (
                            "Observed ({items}): {result.counted}; ? is unrecorded. Nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    _prompts(
                        "Reconcile the sales and test the result against the separate count.",
                        "Which projected balances agree with the physical count slip?",
                        "Use singles and boxes to predict closing stock, then check the observed counts.",
                        evidence=LEDGER + SHEET,
                    ),
                    BALANCE,
                    Call(
                        "check_count",
                        save_as="check",
                        expected="{result.left}",
                        stock_status="{result.status}",
                        count_sheet="{count_sheet}",
                    ),
                    Assistant(
                        (
                            "{items}: projected {result.left}, counted {check.counted}. Check: {check.findings}, respectively.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "sum_singles": (direct_case, _singles),
    "expand_boxes": (direct_case, _boxes),
    "project_stock": (direct_case, _balance),
    "read_count": (direct_case, _count),
    "check_count": (direct_case, _compare),
}
