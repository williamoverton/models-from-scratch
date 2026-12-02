"""Solve affine toy rate crossings exactly within an inclusive usage interval."""

from fractions import Fraction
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
    rng = Random(408217)
    cards = rng.sample(range(100000, 999999), 512)
    for ref, card in zip(rng.sample(range(100000, 999999), 512), cards):
        low = rng.randint(0, 12)
        high = low + rng.randint(5, 24)
        fixed_a, rate_a = rng.randint(250, 450), rng.randint(5, 18)
        shape = rng.choice(
            ("identity", "parallel", "inside", "inside", "boundary", "outside")
        )
        if shape in ("identity", "parallel"):
            rate_b = rate_a
            fixed_b = (
                fixed_a
                if shape == "identity"
                else fixed_a + rng.choice((-15, -6, 6, 15))
            )
        else:
            slope_gap = rng.choice((-4, -3, -2, 2, 3, 4))
            rate_b = rate_a - slope_gap
            roots = {
                "inside": Fraction(2 * rng.randint(low + 1, high - 1) - 1, 2),
                "boundary": rng.choice((low, high)),
                "outside": rng.choice(
                    (low - rng.randint(1, 9), high + rng.randint(1, 9))
                ),
            }
            fixed_b = fixed_a + slope_gap * roots[shape]
        usage = rng.randint(low, high)
        quoted_a = fixed_a + rate_a * usage + rng.choice((0, 0, 0, -2, 3))
        quoted_b = fixed_b + rate_b * usage + rng.choice((0, 0, 0, -3, 2))
        yield (
            f"R{ref}",
            (
                (fixed_a, rate_a),
                (fixed_b, rate_b),
                low,
                high,
                usage,
                f"Q{card}",
                (quoted_a, quoted_b),
            ),
        )


_RATES = dict(_fixtures())
_QUOTES = {row[5]: row[6] for row in _RATES.values()}


def _terms(sheet):
    a, b, *_ = _RATES[sheet]
    return {"a": f"{a[0]} + {a[1]}x", "b": f"{b[0]} + {b[1]}x"}


def _limits(sheet):
    _, _, low, high, *_ = _RATES[sheet]
    return {"low": low, "high": high}


def _cheaper(a, b):
    return "A" if a < b else "B"


def _crossing(sheet):
    (fa, ra), (fb, rb), low, high, *_ = _RATES[sheet]
    if ra == rb and fa == fb:
        finding = "The cost lines are identical throughout."
    elif ra == rb:
        finding = (
            f"Parallel with no equality; {_cheaper(fa, fb)} costs less throughout."
        )
    else:
        root = Fraction(fb - fa, ra - rb)
        if not low <= root <= high:
            finding = (
                f"Equality at x={root} is out of range; "
                f"{_cheaper(fa + ra * low, fb + rb * low)} costs less throughout."
            )
        else:
            sides = []
            if low < root:
                sides.append(f"{_cheaper(rb, ra)} costs less below it")
            if root < high:
                sides.append(f"{_cheaper(ra, rb)} costs less above it")
            finding = f"Equal at x={root}; " + "; ".join(sides) + "."
    return {"range": f"[{low}, {high}]", "finding": finding}


def _point(sheet, units):
    (fa, ra), (fb, rb), low, high, sample, card, _ = _RATES[sheet]
    x = Fraction(units)
    if not low <= x <= high:
        return {"finding": "Usage is outside the documented interval."}
    a, b = fa + ra * x, fb + rb * x
    return {
        "costs": f"{a}/{b}",
        "finding": f"A {a}¢; B {b}¢.",
        "quote": card if x == sample else "none",
    }


def _audit(quote, costs):
    a, b = _QUOTES[quote]
    comparison = "both match" if costs == f"{a}/{b}" else "at least one differs"
    return {"finding": f"Independently quoted: A {a}¢, B {b}¢; {comparison}."}


def _cases(rng, count):
    for sheet in rng.sample(tuple(_RATES), count):
        yield {"sheet": sheet, "units": str(_RATES[sheet][4])}


_SHEET = Parameter(("sheet", "rate_pair"))
SCHEMA = Schema(
    "household_utility_toy_rate_break_even_interval",
    (
        Tool(
            "terms",
            ("read_rate_terms", "affine_cost_inputs"),
            (
                "Read both fixed charges and per-unit rates.",
                "Show the two cost formulas.",
            ),
            (_SHEET,),
        ),
        Tool(
            "limits",
            ("read_usage_domain", "usage_interval"),
            (
                "Read the inclusive usage bounds.",
                "List the archived minimum and maximum usage.",
            ),
            (_SHEET,),
        ),
        Tool(
            "crossing",
            ("solve_rate_crossing", "bounded_cost_equality"),
            (
                "Solve exact equality within the sheet's continuous domain.",
                "Find crossings, identical lines or no in-range equality.",
            ),
            (_SHEET,),
        ),
        Tool(
            "point",
            ("calculate_sample_costs", "price_at_usage"),
            (
                "Price A and B at given usage; return costs as A/B and a quote ref if filed.",
                "Compute both toy costs at one usage and look up its quote ref.",
            ),
            (_SHEET, Parameter(("units", "usage"))),
        ),
        Tool(
            "audit",
            ("compare_filed_quote", "check_cost_pair"),
            (
                "Compare model costs (A/B) with the independent quote.",
                "Check an A/B cents pair against the filed quote.",
            ),
            (Parameter(("quote", "quote_ref")), Parameter(("costs", "modeled_pair"))),
        ),
    ),
    (
        Task(
            "read_formulas",
            (
                (
                    User(
                        (
                            "Read both toy cost formulas from {sheet}; don't solve for a crossover.",
                            "What fixed and per-unit terms are written down for A and B in {sheet}?",
                            "For {sheet}, give the two affine cost lines, no rate recommendation.",
                        )
                    ),
                    Call("terms", sheet="{sheet}"),
                    Assistant(
                        ("In cents at usage x: A = {result.a}; B = {result.b}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_domain",
            (
                (
                    User(
                        (
                            "I haven't decided whether to change the toy range in {sheet}. What bounds are on file?",
                            "Before I propose an edit to {sheet}, read the inclusive usage limits only.",
                            "Tell me the current valid usage interval for {sheet}; I haven't picked new bounds.",
                        )
                    ),
                    Call("limits", sheet="{sheet}"),
                    Assistant(
                        (
                            "Current usage range: [{result.low}, {result.high}], inclusive. No edits made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "solve_crossing",
            (
                (
                    User(
                        (
                            "In the continuous usage range recorded in {sheet}, where do the two toy costs equal each other? Say which is lower off equality.",
                            "Find all in-range break-even usage for {sheet}, and tell me which curve is lower wherever they differ.",
                            "For {sheet}, solve exact cost equality on its documented interval and describe any cheaper portions, just as math.",
                        )
                    ),
                    Call("crossing", sheet="{sheet}"),
                    Assistant(("Usage {result.range}: {result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "price_point",
            (
                (
                    User(
                        (
                            "Calculate the two fictional costs at {units} units in {sheet}, not the crossing.",
                            "For {sheet}, price A and B at usage {units} only.",
                            "What do the two formulas in {sheet} cost at {units} units?",
                        )
                    ),
                    Call("point", sheet="{sheet}", units="{units}"),
                    Assistant(("At {units} units: {result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_quote",
            (
                (
                    User(
                        (
                            "Calculate both {sheet} prices at {units} units and check against the independently filed quote for that sample.",
                            "Price A and B from {sheet} for {units} units, then reconcile with that point's quote card.",
                            "For {sheet} at {units} units, compare the formula results with the separate quote record.",
                        )
                    ),
                    Call("point", sheet="{sheet}", units="{units}"),
                    Call(
                        "audit",
                        save_as="check",
                        quote="{result.quote}",
                        costs="{result.costs}",
                    ),
                    Assistant(
                        ("Modeled at {units} units: {result.finding} {check.finding}",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("terms", _terms),
        ("limits", _limits),
        ("crossing", _crossing),
        ("point", _point),
        ("audit", _audit),
    )
}
