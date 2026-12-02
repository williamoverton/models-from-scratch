"""Allocate tier usage at a tariff change under explicit local rules."""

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
    rng = Random(31853)
    for number in rng.sample(range(10000, 99999), 768):
        days = rng.choice((28, 29, 30, 31))
        old_days = rng.randrange(3, days - 3)
        use = rng.randrange(320, 1301)
        rule = rng.choice(("meter split", "daily share"))
        old = (
            use * old_days // days
            if rule == "daily share"
            else rng.randrange(use // 3, 2 * use // 3)
        )
        new = use - old
        old_cap, new_cap = (rng.randrange(300, 901, 25) for _ in range(2))
        printed_old = max(0, old - old_days * old_cap // days)
        printed_new = max(0, new - (days - old_days) * new_cap // days)
        drift = rng.choice((0, 0, 0, 0, 7, 19))
        boundary = rng.choice((old, old, old, old, None))
        remainder = new + rng.choice((0, 0, 0, 0, 0, -11, 13))
        yield (
            f"TR-{number}",
            (
                days,
                old_days,
                use,
                boundary,
                remainder,
                old_cap,
                new_cap,
                rule,
                rng.randrange(6) != 0,
                rng.randrange(6) != 0,
                f"{printed_old}/{printed_new + drift}",
            ),
        )


PERIODS = dict(_fixtures())


def _rule(period):
    *_, method, approved, scoped, _ = PERIODS[period]
    return {
        "usage": method,
        "threshold": "floor(full cap × segment days / cycle days)",
        "rounding": "daily share floors old usage; balance goes to new",
        "approval": "approved" if approved else "draft",
        "scope": "this tariff change" if scoped else "different tariff change",
    }


def _usage(period):
    days, old_days, use, old, new, *_ = PERIODS[period]
    return {
        "days": days,
        "old_days": old_days,
        "total": use,
        "old_meter": "missing" if old is None else old,
        "new_meter": new,
    }


def _threshold(period):
    _, _, _, _, _, old_cap, new_cap, *_ = PERIODS[period]
    return {"old": old_cap, "new": new_cap}


def _allocate(period):
    days, old_days, total, old, new, old_cap, new_cap, method, approved, scoped, _ = (
        PERIODS[period]
    )
    issues = []
    if not approved:
        issues.append("rule is draft")
    if not scoped:
        issues.append("rule covers a different tariff change")
    if method == "meter split":
        if old is None:
            issues.append("old-side metered usage is missing")
        elif old + new != total:
            issues.append("meter split does not tie to cycle usage")
    if issues:
        return {"period": period, "excess": "unresolved", "basis": "; ".join(issues)}
    if method == "daily share":
        old = total * old_days // days
        new = total - old
    a, b = old_cap * old_days // days, new_cap * (days - old_days) // days
    return {
        "period": period,
        "excess": f"{max(0, old - a)}/{max(0, new - b)}",
        "basis": f"{method}; used {old}/{new}, caps {a}/{b} kWh (old/new)",
    }


def _compare(period, excess):
    printed = PERIODS[period][-1]
    verdict = (
        "no supported allocation"
        if excess == "unresolved"
        else "matches"
        if excess == printed
        else "differs"
    )
    return {"printed": printed, "verdict": verdict}


def _cases(rng, count):
    for period in rng.sample(tuple(PERIODS), count):
        yield {"period": period}


PERIOD = Parameter(("period", "billing_period"))
SCHEMA = Schema(
    id="utility_statement_tier_threshold_proration",
    offer_all_tools=True,
    tools=(
        Tool(
            "rule",
            ("tariff_allocation_rule", "split_policy"),
            (
                "Read the applicable rule record, approval, scope and rounding.",
                "Inspect the supplied boundary allocation policy.",
            ),
            (PERIOD,),
        ),
        Tool(
            "usage",
            ("tariff_boundary_usage", "meter_split_inputs"),
            (
                "Read cycle and segment meter inputs without allocating tiers.",
                "Get total usage, segment days and raw metered split.",
            ),
            (PERIOD,),
        ),
        Tool(
            "threshold",
            ("full_cycle_thresholds", "nominal_tier_caps"),
            (
                "Read old/new full-cycle tier caps before proration.",
                "Look up both tariffs' unprorated allowances.",
            ),
            (PERIOD,),
        ),
        Tool(
            "allocate",
            ("allocate_tariff_excess", "rebuild_tier_split"),
            (
                "Recompute old/new excess kWh only under a supported split rule.",
                "Apply approved tariff proration; report blockers instead of guessing.",
            ),
            (PERIOD,),
        ),
        Tool(
            "compare",
            ("audit_printed_excess", "compare_billed_tiers"),
            (
                "Compare printed old/new excess with recomputation; 'unresolved' reads the print only.",
                "Check printed excess against an old/new pair or 'unresolved'.",
            ),
            (PERIOD, Parameter(("excess", "rebuilt_excess"))),
        ),
    ),
    tasks=(
        Task(
            "rule_record",
            (
                (
                    User(
                        (
                            "What allocation rule was supplied for {period}, and is it approved for this change?",
                            "Show the split and rounding policy on {period}, not the tier quantities.",
                            "For {period}, check the proration rule's scope and approval and tell me how it works.",
                        )
                    ),
                    Call("rule"),
                    Assistant(
                        (
                            "{result.approval} for {result.scope}; usage: {result.usage}. Threshold: {result.threshold}. "
                            "Daily rounding: {result.rounding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_usage",
            (
                (
                    User(
                        (
                            "Show cycle days, old-tariff days and raw meter kWh on each side of {period}. Include the total.",
                            "Read the metered split inputs for {period}; do not fill in a missing segment.",
                            "Get {period}'s total and segment meter readings in kWh, with the day counts.",
                        )
                    ),
                    Call("usage"),
                    Assistant(
                        (
                            "{result.days} days, {result.old_days} old; total {result.total} kWh, meter old/new "
                            "{result.old_meter}/{result.new_meter}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unprorated_caps",
            (
                (
                    User(
                        (
                            "Show the full-cycle allowances under both tariffs for {period}.",
                            "For {period}, which nominal first-tier caps are on file? Don't prorate them yet.",
                            "Read old and new tier thresholds before allocating days for {period}.",
                        )
                    ),
                    Call("threshold"),
                    Assistant(
                        (
                            "Full-cycle caps: old {result.old} kWh; new {result.new} kWh.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "allocate_excess",
            (
                (
                    User(
                        (
                            "Use only the supplied rule to rebuild excess kWh either side of the change in {period}.",
                            "Prorate {period}'s tier threshold and give old/new excess, or explain the blocker.",
                            "Find usage above the two prorated caps for {period}; don't invent a split.",
                        )
                    ),
                    Call("allocate"),
                    Assistant(
                        ("Old/new excess kWh: {result.excess}. {result.basis}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_printed_tiers",
            (
                (
                    User(
                        (
                            "Check printed excess kWh for {period} against a fresh allocation. Show the print either way.",
                            "For {period}, read the printed old/new excess and check it against the supplied rule if supported.",
                            "Audit {period}'s printed tier split using an independent rebuild when possible.",
                        )
                    ),
                    Call("allocate", save_as="calc"),
                    Call("compare", period="{calc.period}", excess="{calc.excess}"),
                    Assistant(
                        (
                            "Old/new excess kWh: printed {result.printed}, rebuilt {calc.excess}; "
                            "{result.verdict}. {calc.basis}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("rule", _rule),
        ("usage", _usage),
        ("threshold", _threshold),
        ("allocate", _allocate),
        ("compare", _compare),
    )
}
