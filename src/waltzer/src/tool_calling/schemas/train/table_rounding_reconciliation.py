"""Distinguish cell rounding from fixed-total apportionment of percentage points."""

from decimal import Decimal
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


_ROWS = ("A", "B", "C", "D")


def _records():
    rng = Random(5409)
    tables = rng.sample(range(10000, 99000), 120)
    sources = rng.sample(range(10000, 99000), len(tables))
    briefs = rng.sample(range(10000, 99000), len(tables))
    for table, source, brief in zip(tables, sources, briefs, strict=True):
        exact_total = rng.choice((80, 90, 100))
        floors = [rng.randint(12, 21) for _ in range(3)]
        tails = rng.choice(((5, 5, 0, 0), (5, 5, 2, 8), (4, 4, 2, 0), (2, 3, 7, 8)))
        floors.append(exact_total - sum(floors) - sum(tails) // 10)
        cells = list(map(lambda whole, tail: 10 * whole + tail, floors, tails))
        rng.shuffle(cells)
        order = ">".join(rng.sample(_ROWS, len(_ROWS)))
        # The brief is a separate document, with its own target and tie instruction.
        target = exact_total + rng.choice((0, 0, 0, -1, 1))
        priority = order if rng.randrange(4) else "not set"
        yield (
            f"T{table}",
            (
                dict(zip(_ROWS, cells, strict=True)),
                f"X{source}",
                target,
                priority,
                f"R{brief}",
                order,
            ),
        )


_TABLES = dict(_records())
_SOURCES = {row[1]: table for table, row in _TABLES.items()}


def _display(cells):
    return ", ".join(f"{row}={value}%" for row, value in cells.items())


def _exact(table):
    cells, ref, *_ = _TABLES[table]
    return {
        "shares": _display(
            {row: Decimal(value).scaleb(-1) for row, value in cells.items()}
        ),
        "total": sum(cells.values()) // 10,
        "ref": ref,
    }


def _independent(table):
    rounded = {row: (value + 5) // 10 for row, value in _TABLES[table][0].items()}
    return {"shares": _display(rounded), "total": sum(rounded.values())}


def _preview(table, total, priority):
    cells = _TABLES[table][0]
    order = priority.split(">")
    if int(total) * 10 != sum(cells.values()) or sorted(order) != list(_ROWS):
        return {"status": "target or tie order not supported"}
    shares = {row: value // 10 for row, value in cells.items()}
    by_remainder = sorted(order, key=lambda row: cells[row] % 10, reverse=True)
    for row in by_remainder[: int(total) - sum(shares.values())]:
        shares[row] += 1
    return {"shares": _display(shares), "total": int(total)}


def _brief(table):
    _, _, total, priority, ref, _ = _TABLES[table]
    return {"target": total, "priority": priority, "ref": ref}


def _stage(source, brief):
    table = _SOURCES[source]
    policy = _brief(table)
    if brief != policy["ref"]:
        return {"status": "not staged"}
    preview = _preview(table, str(policy["target"]), policy["priority"])
    if "shares" not in preview:
        return {"status": "not staged"}
    return {**preview, "draft": f"rounded-{brief}"}


def _cases(rng, count, *, ready=None):
    tables = [
        table
        for table, (cells, _, target, priority, _, _) in _TABLES.items()
        if ready is None
        or ready == (sum(cells.values()) == target * 10 and priority != "not set")
    ]
    for _ in range(count):
        table = rng.choice(tables)
        cells, _, _, _, _, order = _TABLES[table]
        yield {"table": table, "target": sum(cells.values()) // 10, "priority": order}


TABLE = Parameter(("table", "sheet_ref"))
EXACT = Call("exact", table="{table}", save_as="raw")
BRIEF = Call("brief", table="{table}", save_as="rules")
RECONCILE = User(
    (
        "For {table}, stage a largest-remainder draft only if the rounding brief's target matches the exact total and it supplies the tie order.",
        "Compare {table}'s source total with the approved brief. Draft whole percentages by largest remainder only if totals agree and ties have an approved order.",
        "Draft the fixed-total rounding for {table} if the brief has a tie order and its target equals the unrounded total; otherwise tell me what's missing or off.",
    )
)


def _reconcile(ready):
    evidence = (RECONCILE, EXACT, BRIEF)
    if ready:
        return (
            *evidence,
            Call("stage", source="{raw.ref}", brief="{rules.ref}"),
            Assistant(
                (
                    "Both totals are {result.total}%; the tie order is {rules.priority}. Staged {result.draft}: {result.shares}.",
                )
            ),
        )
    return (
        *evidence,
        Assistant(
            (
                "Source total: {raw.total}%. Brief target: {rules.target}%; tie order: {rules.priority}. I didn't stage a draft: the totals must agree and a tie order must be set.",
            )
        ),
    )


SIMULATIONS = {
    "exact": (direct_case, _exact),
    "independent": (direct_case, _independent),
    "preview": (direct_case, _preview),
    "brief": (direct_case, _brief),
    "stage": (direct_case, _stage),
}

SCHEMA = Schema(
    id="table_rounding_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "exact",
            ("read_exact_shares", "unrounded_table"),
            (
                "Read exact shares and their sum.",
                "Get source percentages before rounding.",
            ),
            (TABLE,),
        ),
        Tool(
            "independent",
            ("round_each_share", "cell_rounding_preview"),
            (
                "Round cells half-up without balancing the sum.",
                "Preview independent whole-percent rounding.",
            ),
            (TABLE,),
        ),
        Tool(
            "preview",
            ("preview_balanced_shares", "largest_remainder_preview"),
            (
                "Allocate the exact total by largest remainder; > orders ties first to last.",
                "Preview fixed-total rounding with a >-separated tie order.",
            ),
            (
                TABLE,
                Parameter(("total", "whole_total")),
                Parameter(("priority", "tie_order")),
            ),
        ),
        Tool(
            "brief",
            ("read_rounding_brief", "approved_rounding_rule"),
            (
                "Read the approved target and tie order, if set.",
                "Get rounding instructions from the separate brief.",
            ),
            (TABLE,),
        ),
        Tool(
            "stage",
            ("stage_balanced_table", "draft_whole_shares"),
            (
                "Stage largest-remainder shares using matching source and brief refs.",
                "Draft a balanced table under an approved tie order.",
            ),
            (Parameter(("source", "exact_ref")), Parameter(("brief", "rule_ref"))),
        ),
    ),
    tasks=(
        *(
            Task(
                "reconcile_ready" if ready else "reconcile_blocked",
                (_reconcile(ready),),
                partial(_cases, ready=ready),
            )
            for ready in (True, False)
        ),
        Task(
            "exact",
            (
                (
                    User(
                        (
                            "Read the exact percentage for each row in {table} and their total. No rounding.",
                            "What does {table} add up to before any rounding? Include the source shares.",
                            "Show {table}'s unrounded percentages and exact sum, not a whole-number table.",
                        )
                    ),
                    EXACT,
                    Assistant(("{raw.shares}. The exact total is {raw.total}%.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "independent",
            (
                (
                    User(
                        (
                            "Round each share in {table} independently to a whole percent, half-up. What total does that give?",
                            "For {table}, use ordinary half-up rounding on each cell and show the sum. Don't make it balance.",
                            "Preview {table} with half-up whole percentages. Leave any total drift alone and report the sum.",
                        )
                    ),
                    Call("independent", table="{table}"),
                    Assistant(
                        (
                            "{result.shares}. Independent half-up rounding gives a {result.total}% sum.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "fixed_total_preview",
            (
                (
                    User(
                        (
                            "Preview whole percentages for {table}, keeping the total at {target}% by largest remainder. Break ties in this order: {priority}.",
                            "For {table}, show a {target}% whole-point allocation by largest remainder, tie precedence {priority}. No edits.",
                            "How would {table} round to whole percentages with a fixed {target}% sum? Use largest remainders and priority {priority} for ties.",
                        )
                    ),
                    Call(
                        "preview",
                        table="{table}",
                        total="{target}",
                        priority="{priority}",
                    ),
                    Assistant(
                        (
                            "{result.shares}; total {result.total}% with tie priority {priority}. Nothing staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unapproved_replacement",
            (
                (
                    User(
                        (
                            "I might replace {table}'s numbers. Before I decide, read the approved target and tie order; don't stage anything yet.",
                            "What target and priority does the rounding brief give for {table}? I'm not approving a rewrite yet.",
                            "Look up {table}'s prescribed total and tie priority, but wait for my go-ahead before changing the draft.",
                        )
                    ),
                    BRIEF,
                    Assistant(
                        (
                            "Brief target: {rules.target}%. Tie priority: {rules.priority}. No draft staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
