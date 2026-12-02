"""Convert register ticks separately across a toy meter multiplier cutover."""

from datetime import date, timedelta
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
    rng = Random(758261)
    for ref in rng.sample(range(100000, 999999), 512):
        span = rng.randint(2, 8)
        day = date(2025, 1, 1) + timedelta(days=rng.randrange(330))
        factors = tuple(
            rng.choice((Fraction(1, 2), Fraction(3, 2), Fraction(2), Fraction(3)))
            for _ in range(2)
        )
        before, at, after = (
            rng.randint(100, 300),
            rng.randint(320, 440),
            rng.randint(460, 600),
        )
        # The independent delivery worksheet may disagree with the register reconstruction.
        delivery = (
            (after - at) * factors[1]
            - (at - before) * factors[0]
            + rng.choice((0, 0, -3, 4))
        )
        records = [(factor, factor) for factor in factors]
        side = rng.randrange(2)
        status = rng.choice(("exact", "exact", "bounds", "missing"))
        if status == "bounds":
            actual = factors[side]
            records[side] = (actual - Fraction(1, 4), actual + Fraction(1, 2))
        elif status == "missing":
            records[side] = None
        yield f"M{ref}", (day, span, (before, at, after), records, delivery)


_REGISTER = dict(_fixtures())


def _cutover(case):
    day, span, *_ = _REGISTER[case]
    return {
        "day": str(day),
        "start": str(day - timedelta(days=span)),
        "end": str(day + timedelta(days=span)),
        "days": span,
    }


def _readings(case):
    _, _, (opening, boundary, closing), _, _ = _REGISTER[case]
    return {
        "opening": opening,
        "boundary": boundary,
        "closing": closing,
        "before": boundary - opening,
        "after": closing - boundary,
    }


def _interval(bounds):
    if bounds is None:
        return "unknown"
    low, high = bounds
    return str(low) if low == high else f"[{low}, {high}]"


def _calibration(case):
    _, _, _, records, _ = _REGISTER[case]
    return {
        side: _interval(bounds) for side, bounds in zip(("before", "after"), records)
    }


def _converted(case):
    _, _, (first, boundary, last), records, _ = _REGISTER[case]
    totals = [
        None if bounds is None else tuple(ticks * factor for factor in bounds)
        for ticks, bounds in zip((boundary - first, last - boundary), records)
    ]
    before, after = totals
    if before is None or after is None:
        delta = None
        finding = "held: a multiplier has neither an exact value nor documented bounds"
    else:
        delta = (after[0] - before[1], after[1] - before[0])
        finding = _interval(delta) + " units"
    exact = str(delta[0]) if delta is not None and delta[0] == delta[1] else "unknown"
    return {
        "before": _interval(before),
        "after": _interval(after),
        "change": finding,
        "exact": exact,
    }


def _verify(case, delta):
    delivery = _REGISTER[case][-1]
    if delta == "unknown":
        return {
            "finding": "No exact register delta to reconcile; the independent delivery worksheet does not supply a multiplier."
        }
    observed = Fraction(delta)
    if observed == delivery:
        return {"finding": "The independently logged delivery delta agrees."}
    return {
        "finding": f"The independent delivery delta is {delivery} units, not {delta}."
    }


def _cases(rng, count):
    for case in rng.sample(tuple(_REGISTER), count):
        yield {"case": case}


_CASE = Parameter(("case", "register_ref"))
_REPORT = "Before/after converted units: {result.before} / {result.after}. After minus before: {result.change}."
SCHEMA = Schema(
    "household_utility_reading_multiplier_change",
    (
        Tool(
            "cutover",
            ("read_cutover_dates", "effective_date_window"),
            (
                "Read the multiplier effective date and comparison spans.",
                "Find the boundary date and period lengths.",
            ),
            (_CASE,),
        ),
        Tool(
            "readings",
            ("read_raw_register", "register_ticks"),
            (
                "Read opening, boundary and closing ticks without scaling.",
                "Show raw register readings and increments.",
            ),
            (_CASE,),
        ),
        Tool(
            "calibration",
            ("read_documented_multipliers", "lookup_scale_evidence"),
            (
                "Read exact factors or documented ranges on either side.",
                "Show what multiplier evidence is on file.",
            ),
            (_CASE,),
        ),
        Tool(
            "converted",
            ("compare_scaled_intervals", "cutover_usage_change"),
            (
                "Apply each interval's own multiplier; bound or hold unknowns.",
                "Calculate converted usage across the cutover.",
            ),
            (_CASE,),
        ),
        Tool(
            "verify",
            ("check_delivery_worksheet", "audit_register_delta"),
            (
                "Compare supplied exact delta to independent delivery evidence; use unknown if unavailable.",
                "Reconcile a register delta with the delivery worksheet; unknown means no exact delta.",
            ),
            (_CASE, Parameter(("delta", "exact_change"))),
        ),
    ),
    (
        Task(
            "locate_boundary",
            (
                (
                    User(
                        (
                            "Which date splits the two comparison periods for {case}, and how long are they?",
                            "Give the multiplier cutover and period dates for {case}; no usage math.",
                            "Read the effective date and the before/after windows for {case}.",
                        )
                    ),
                    Call("cutover"),
                    Assistant(
                        (
                            "Cutover {result.day}: {result.start} to cutover, then cutover to {result.end}; {result.days} days each.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_register",
            (
                (
                    User(
                        (
                            "For {case}, read the three register values and the two unscaled increments.",
                            "What did the counter show before, at, and after the cutover in {case}? Include tick changes.",
                            "Show the raw ticks for {case}, without applying multipliers.",
                        )
                    ),
                    Call("readings"),
                    Assistant(
                        (
                            "Readings: {result.opening} → {result.boundary} → {result.closing}. Increments: {result.before}, {result.after} ticks.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "calibration_evidence",
            (
                (
                    User(
                        (
                            "I might request a correction for {case}. First tell me what multiplier evidence is documented on each side.",
                            "For {case}, look up the recorded factors or ranges only; I haven't approved any correction.",
                            "What before and after scale evidence is on file for {case}? Don't fill a missing factor.",
                        )
                    ),
                    Call("calibration"),
                    Assistant(
                        (
                            "Documented units per tick — before: {result.before}; after: {result.after}. No factors inferred or changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_usage",
            (
                (
                    User(
                        (
                            "Compare {case}'s converted before/after usage. Use documented factors or bounds, not guesses.",
                            "Scale each interval in {case} on its own and report the after-minus-before change if supported.",
                            "What's the actual or bounded usage change for {case} across the multiplier cutover?",
                        )
                    ),
                    Call("converted"),
                    Assistant((_REPORT,)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_delivery",
            (
                (
                    User(
                        (
                            "Calculate the converted change for {case}, then check it against the separate delivery worksheet.",
                            "Reconcile {case}'s register-derived after-minus-before with the delivery log; don't assume missing factors.",
                            "For {case}, compute the scaled comparison and see whether an exact change agrees with the independent worksheet.",
                        )
                    ),
                    Call("converted"),
                    Call(
                        "verify", save_as="audit", case="{case}", delta="{result.exact}"
                    ),
                    Assistant((_REPORT + " {audit.finding}",)),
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
        ("cutover", _cutover),
        ("readings", _readings),
        ("calibration", _calibration),
        ("converted", _converted),
        ("verify", _verify),
    )
}
