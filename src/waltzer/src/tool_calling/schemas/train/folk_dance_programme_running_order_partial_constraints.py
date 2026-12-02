"""Reason about strict precedence without treating it as adjacency or a schedule."""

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

_TITLES = (
    "Back Lane",
    "Bright Hill",
    "Cattail",
    "Deep Water",
    "East Gate",
    "Firelight",
    "Grey Heron",
    "Hill Farm",
)
# Isolated pair, forks, two chains, partial and total chains, and directed cycles.
_SHAPES = (
    ((0, 1),),
    ((0, 1), (0, 2)),
    ((0, 2), (1, 2), (2, 3)),
    ((0, 1), (2, 3)),
    ((0, 1), (1, 2)),
    ((0, 1), (1, 2), (2, 3)),
    ((0, 1), (1, 0)),
    ((0, 1), (1, 2), (2, 0)),
)


def _fixtures():
    rng = Random(86332)
    constraints, runs = {}, {}
    sheet_refs, run_refs = (rng.sample(range(10000, 99999), 460) for _ in range(2))
    for sheet_ref, run_ref in zip(sheet_refs, run_refs, strict=True):
        sheet, run = f"S{sheet_ref}", f"R{run_ref}"
        titles = tuple(rng.sample(_TITLES, 4))
        edges = tuple((titles[a], titles[b]) for a, b in rng.choice(_SHAPES))
        constraints[sheet] = (tuple(sorted(titles)), edges, run)
        # The stage record can obey or breach the paper constraints. Its order is sampled separately.
        runs[run] = tuple(rng.sample(titles, len(titles)))
    return constraints, runs


_CONSTRAINTS, _RUNS = _fixtures()


def _breaks(order, edges):
    positions = {title: index for index, title in enumerate(order)}
    return [(a, b) for a, b in edges if positions[a] >= positions[b]]


def _orders(sheet):
    titles, edges, _ = _CONSTRAINTS[sheet]
    return [order for order in permutations(titles) if not _breaks(order, edges)]


def _notes(sheet):
    titles, edges, run = _CONSTRAINTS[sheet]
    return {
        "items": ", ".join(titles),
        "rules": "; ".join(f"{a} before {b}" for a, b in edges),
        "run": run,
    }


def _direction(sheet, first, second):
    orders = _orders(sheet)
    if not orders:
        return {"claim": "The notes contradict one another; no valid order exists."}
    forward = sum(order.index(first) < order.index(second) for order in orders)
    if forward == len(orders):
        claim = f"{first} must be before {second}."
    elif not forward:
        claim = f"{second} must be before {first}."
    else:
        claim = "Both relative orders are possible."
    return {"claim": claim}


def _adjacency(sheet, first, second):
    orders = _orders(sheet)
    if not orders:
        return {"claim": "The notes contradict one another; no valid order exists."}
    adjacent = sum(order.index(second) == order.index(first) + 1 for order in orders)
    if adjacent == len(orders):
        claim = f"{second} must immediately follow {first}."
    elif adjacent:
        claim = f"{second} can immediately follow {first}, but need not."
    else:
        claim = f"{second} cannot immediately follow {first}."
    return {"claim": claim}


def _feasibility(sheet):
    orders = _orders(sheet)
    count = len(orders)
    if not count:
        claim = "No full order is consistent; the notes conflict."
    elif count == 1:
        claim = f"One full order is consistent: {' → '.join(orders[0])}."
    else:
        claim = f"{count} full orders are consistent; there is no unique schedule."
    return {"claim": claim}


def _run(run):
    return {"order": " → ".join(_RUNS[run])}


def _cases(rng, count):
    for sheet in rng.sample(tuple(_CONSTRAINTS), count):
        titles, edges, run = _CONSTRAINTS[sheet]
        first, second = rng.sample(titles, 2)
        breaks = _breaks(_RUNS[run], edges)
        verdict = (
            "The stage order satisfies every recorded rule."
            if not breaks
            else "The stage order violates: "
            + "; ".join(f"{a} before {b}" for a, b in breaks)
            + "."
        )
        yield {
            "sheet": sheet,
            "first": first,
            "second": second,
            "run": run,
            "verdict": verdict,
        }


_PARAMS = {
    "sheet": ("sheet", "constraint_ref"),
    "first": ("first", "item_a"),
    "second": ("second", "item_b"),
    "run": ("run", "stage_ref"),
}


def _tool(key, alias, descriptions, *fields):
    return Tool(
        key,
        (key, alias),
        descriptions,
        tuple(Parameter(_PARAMS[field]) for field in fields),
    )


def _task(key, prompts, tool, answer, *fields):
    return Task(
        key,
        (
            (
                User(prompts),
                Call(tool, **{field: "{" + field + "}" for field in fields}),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SCHEMA = Schema(
    "folk_dance_programme_running_order_partial_constraints",
    (
        _tool(
            "read_precedence",
            "running_order_notes",
            (
                "Read the recorded precedence rules.",
                "Show direct order constraints only.",
            ),
            "sheet",
        ),
        _tool(
            "relative_order",
            "precedence_entailment",
            ("Determine forced relative order.", "Test which item must be earlier."),
            "sheet",
            "first",
            "second",
        ),
        _tool(
            "immediate_successor",
            "order_adjacency",
            (
                "Test whether B immediately follows A.",
                "Distinguish forced, possible and impossible adjacency.",
            ),
            "sheet",
            "first",
            "second",
        ),
        _tool(
            "count_feasible_orders",
            "schedule_options",
            (
                "Count full orders consistent with the rules.",
                "Check schedule uniqueness or contradiction.",
            ),
            "sheet",
        ),
        _tool(
            "read_stage_order",
            "performed_sequence",
            (
                "Read the observed stage sequence.",
                "Get the running order recorded on stage.",
            ),
            "run",
        ),
    ),
    (
        _task(
            "notes",
            (
                "Before I set the order, read the raw rules in {sheet}; don't schedule anything.",
                "Show me the direct precedence notes in {sheet}, not inferred placements.",
                "Read back the recorded ordering constraints from {sheet}. Leave the programme untouched.",
            ),
            "read_precedence",
            "The sheet records: {result.rules}. No schedule was set.",
            "sheet",
        ),
        _task(
            "relative",
            (
                "Under {sheet}, which must come earlier: {first} or {second}, if either?",
                "Does {sheet} force an order between {first} and {second}? They need not be neighbors.",
                "For {first} and {second}, determine their relative order from {sheet}, or say if it isn't fixed.",
            ),
            "relative_order",
            "{result.claim}",
            "sheet",
            "first",
            "second",
        ),
        _task(
            "adjacency",
            (
                "Under {sheet}, must {second} run immediately after {first}, or is it only possible or impossible?",
                "Check the exact next slot in {sheet}: {first} followed directly by {second}.",
                "Does {sheet} force or merely allow {second} to go right after {first}, or rule it out?",
            ),
            "immediate_successor",
            "{result.claim}",
            "sheet",
            "first",
            "second",
        ),
        _task(
            "feasibility",
            (
                "How many complete running orders satisfy {sheet}? Don't pick one if there's a choice.",
                "Does {sheet} determine a single feasible schedule? Give the number of valid orders.",
                "Count the schedules allowed by {sheet}, including zero if the rules conflict.",
            ),
            "count_feasible_orders",
            "{result.claim}",
            "sheet",
        ),
        _task(
            "recorded",
            (
                "What order does stage record {run} actually show?",
                "Read the observed running order from {run}, not the planning sheet.",
                "Give me the sequence as it happened, using stage log {run}.",
            ),
            "read_stage_order",
            "The stage record shows {result.order}.",
            "run",
        ),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Check the actual order against all rules in {sheet}, using the linked stage record.",
                            "For {sheet}, compare the stage sequence with the written rules and report any breaches.",
                            "Verify whether the linked stage log satisfies the precedence notes in {sheet}; don't change either.",
                        )
                    ),
                    Call("read_precedence", sheet="{sheet}"),
                    Call("read_stage_order", save_as="stage", run="{result.run}"),
                    Assistant(("Stage: {stage.order}. {verdict}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_precedence": (direct_case, _notes),
    "relative_order": (direct_case, _direction),
    "immediate_successor": (direct_case, _adjacency),
    "count_feasible_orders": (direct_case, _feasibility),
    "read_stage_order": (direct_case, _run),
}
