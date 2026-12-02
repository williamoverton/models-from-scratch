"""Bound fictional carryover per issue cohort without guessing usage dates."""

from datetime import date, timedelta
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


COHORTS = ("Spring", "Summer")


def _attainable(close, opening, cap, use):
    quantity, first, last = use
    before = min(cap, opening - quantity)
    after = min(cap, opening)
    if last <= close:
        return (before,)
    if first > close or before == after:
        return (after,)
    # Each cohort has one debit: it falls wholly before/on close or wholly after.
    return before, after


def _records():
    rng = Random(73457)
    numbers = rng.sample(range(1000, 10000), 2 * 480)
    for i in range(0, len(numbers), 2):
        cycle, log = f"C{numbers[i]}", f"L{numbers[i + 1]}"
        close = date(2026, rng.randint(1, 12), rng.randint(18, 27))
        opening = tuple(rng.randint(4, 9) for _ in COHORTS)
        caps = tuple(rng.randint(2, 8) for _ in COHORTS)
        starts = tuple(rng.randint(-4, 3) for _ in COHORTS)
        uses = tuple(
            (
                rng.randint(1, balance),
                close + timedelta(days=offset),
                close + timedelta(days=offset + rng.randint(0, 5)),
            )
            for balance, offset in zip(opening, starts, strict=True)
        )
        # The closeout register used its own transcription. Some entries omit
        # the debit altogether; others incorrectly book only part of it.
        register = []
        for balance, cap, (n, first, last) in zip(opening, caps, uses, strict=True):
            debit = rng.choice(
                (n if first <= close else 0, n if last <= close else 0, 0, n // 2)
            )
            register.append(min(cap, balance - debit))
        yield cycle, (log, close, opening, caps, uses, tuple(register))


CYCLES = dict(_records())
BY_LOG = {record[0]: cycle for cycle, record in CYCLES.items()}


def _cohorts(values):
    return "; ".join(
        f"{label} {value}" for label, value in zip(COHORTS, values, strict=True)
    )


def _grants(cycle):
    log, close, opening, _, _, _ = CYCLES[cycle]
    return {"close": str(close), "opening": _cohorts(opening), "usage_log": log}


def _caps(cycle):
    return {"cap": _cohorts(CYCLES[cycle][3])}


def _usage(log):
    _, _, _, _, uses, _ = CYCLES[BY_LOG[log]]
    return {
        "use": _cohorts(
            f"{n} on {first}–{last}" if first != last else f"{n} on {first}"
            for n, first, last in uses
        )
    }


def _totals(cycle):
    _, close, opening, caps, uses, _ = CYCLES[cycle]
    return tuple(
        _attainable(close, balance, cap, use)
        for balance, cap, use in zip(opening, caps, uses, strict=True)
    )


def _estimate(log):
    cycle = BY_LOG[log]
    _, close, _, caps, uses, _ = CYCLES[cycle]
    totals = _totals(cycle)
    bounds = _cohorts(
        values[0] if len(values) == 1 else f"{values[0]}–{values[-1]}"
        for values in totals
    )
    attainable = _cohorts(" or ".join(map(str, values)) for values in totals)
    uncertainty = tuple(
        label for label, values in zip(COHORTS, totals, strict=True) if len(values) > 1
    )
    ambiguous = _cohorts(
        f"{n} maybe"
        if first <= close < last
        else f"{n if last <= close else 0} certain"
        for n, first, last in uses
    )
    return {
        "carry": bounds,
        "attainable": attainable,
        "caps": _cohorts(caps),
        "use_by_close": ambiguous,
        "uncertain": ", ".join(uncertainty) or "none",
    }


def _statement(cycle):
    return {"posted": _cohorts(CYCLES[cycle][5])}


def _verdict(cycle):
    totals = _totals(cycle)
    pairs = tuple(zip(CYCLES[cycle][5], totals, strict=True))
    if any(not values[0] <= amount <= values[-1] for amount, values in pairs):
        return "outside_bounds"
    if any(amount not in values for amount, values in pairs):
        return "inside_gap"
    if any(len(values) > 1 for values in totals):
        return "compatible"
    return "exact"


def _cases(rng, count, *, verdict=None):
    pool = tuple(
        cycle for cycle in CYCLES if verdict is None or _verdict(cycle) == verdict
    )
    for cycle in rng.choices(pool, k=count):
        yield {"cycle": cycle}


GRANTS = Call("grants", cycle="{cycle}", save_as="grants")
ESTIMATE = Call("estimate", log="{grants.usage_log}", save_as="estimate")
STATEMENT = Call("statement", cycle="{cycle}", save_as="register")
RECONCILE = User(
    (
        "Does the posted carryover for {cycle} agree with what the dated records can support? Reconcile it without edits.",
        "Check both posted cohorts for {cycle} against the calculated carryover, allowing for unresolved use dates.",
        "Audit the closeout on {cycle}: say whether the posted figures match, merely fit, or are impossible.",
    )
)


def _audit(verdict, reply):
    return Task(
        f"audit_{verdict}",
        ((RECONCILE, GRANTS, ESTIMATE, STATEMENT, Assistant((reply,))),),
        partial(_cases, verdict=verdict),
    )


CYCLE = Parameter(("cycle", "closeout_ref"))
LOG = Parameter(("log", "usage_ref"))
SCHEMA = Schema(
    id="coworking_daypass_carryover_cap_cohort",
    offer_all_tools=True,
    tools=(
        Tool(
            "grants",
            ("read_cohort_grants", "get_rollover_opening"),
            (
                "Read opening cohort balances and linked use log.",
                "Get opening grants and the inclusive close date.",
            ),
            (CYCLE,),
        ),
        Tool(
            "caps",
            ("read_cohort_caps", "get_rollover_limits"),
            (
                "Read each cohort's carryover cap.",
                "Get cohort limits, not actual rollover.",
            ),
            (CYCLE,),
        ),
        Tool(
            "usage",
            ("read_cohort_uses", "get_usage_windows"),
            (
                "Read debit quantities and possible dates by log.",
                "Get dated usage windows, not a carryover estimate.",
            ),
            (LOG,),
        ),
        Tool(
            "estimate",
            ("bound_cohort_carryover", "calculate_rollover"),
            (
                "Use the linked log and caps to bound carryover at close.",
                "Compute each cohort's capped balance after possible use through close.",
            ),
            (LOG,),
        ),
        Tool(
            "statement",
            ("read_posted_carryover", "get_closeout_register"),
            (
                "Read independently posted rollover by cohort.",
                "Get actual closeout figures, not estimates.",
            ),
            (CYCLE,),
        ),
    ),
    tasks=(
        Task(
            "caps_only",
            (
                (
                    User(
                        (
                            "Which cap applies to each cohort for {cycle}?",
                            "Show me the rollover limits on {cycle}, not the balances.",
                            "For {cycle}, just read the Spring and Summer cap memo.",
                        )
                    ),
                    Call("caps", cycle="{cycle}"),
                    Assistant(("Per-cohort caps: {result.cap}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "usage_only",
            (
                (
                    User(
                        (
                            "What are the unresolved use dates and quantities on {cycle}?",
                            "For {cycle}, pull the underlying cohort usage windows, not a rollover total.",
                            "Show possible dates for debits in {cycle}'s linked log.",
                        )
                    ),
                    GRANTS,
                    Call("usage", log="{grants.usage_log}"),
                    Assistant(("Usage: {result.use}. Close date: {grants.close}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "post_only",
            (
                (
                    User(
                        (
                            "Before I decide on adjustments for {cycle}, what rollover was actually posted?",
                            "Read the closeout export on {cycle}. Leave both cohorts unchanged for now.",
                            "Show statement carryover by cohort for {cycle}, as filed. Don't propose a correction.",
                        )
                    ),
                    STATEMENT,
                    Assistant(("Posted: {register.posted}. Nothing changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "estimate",
            (
                (
                    User(
                        (
                            "Calculate carryover for {cycle} by cohort. Give ranges where dates leave it unsettled.",
                            "For {cycle}, how much could each cohort carry into the next period after its cap?",
                            "Give me exact or bounded rollover for {cycle}; don't treat a possible use as certain.",
                        )
                    ),
                    GRANTS,
                    ESTIMATE,
                    Assistant(
                        (
                            "Carryover: {estimate.carry}. Through {grants.close} inclusive, use was {estimate.use_by_close}. Unsettled cohorts: {estimate.uncertain}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _audit(
            "exact",
            "Posted {register.posted} matches the exact calculation for both cohorts.",
        ),
        _audit(
            "compatible",
            "Posted {register.posted} is attainable ({estimate.attainable}), but unresolved use dates prevent exact reconciliation.",
        ),
        _audit(
            "outside_bounds",
            "Posted {register.posted} falls outside the bounds ({estimate.carry}) for at least one cohort.",
        ),
        _audit(
            "inside_gap",
            "Posted {register.posted} is within the bounds, but the only attainable totals are {estimate.attainable}. A single debit cannot be split across close.",
        ),
    ),
)
SIMULATIONS = {
    "grants": (direct_case, _grants),
    "caps": (direct_case, _caps),
    "usage": (direct_case, _usage),
    "estimate": (direct_case, _estimate),
    "statement": (direct_case, _statement),
}
