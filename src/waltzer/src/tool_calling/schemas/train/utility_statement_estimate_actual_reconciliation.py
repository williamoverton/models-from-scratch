"""Read-only reconciliation of one estimated utility billing cycle."""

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
    rng = Random(74190)
    for number in rng.sample(range(10000, 99999), 768):
        estimate = rng.randrange(1800, 12501)
        change = rng.choice((-1, 1)) * rng.randrange(117, 1301)
        actual = estimate + change
        mode = rng.choice(("delta", "replacement"))
        reversal = (
            rng.choice(("none", "none", "full", "partial"))
            if mode == "delta"
            else rng.choice(("full", "full", "none", "partial"))
        )
        drift = rng.choice((0, 0, 0, 0, -325, 710))
        yield (
            f"CY-{number}",
            (
                estimate,
                change if mode == "delta" else actual,
                mode,
                reversal,
                rng.randrange(5) != 0,
                rng.randrange(5) != 0,
                actual + drift,
            ),
        )


CYCLES = dict(_fixtures())


def _estimate(cycle):
    return {"cents": CYCLES[cycle][0], "state": "posted"}


def _adjustment(cycle):
    _, amount, mode, _, linked, posted, _ = CYCLES[cycle]
    return {
        "cents": amount,
        "mode": mode,
        "scope": "this cycle" if linked else "another cycle",
        "state": "posted" if posted else "pending",
    }


def _reversal(cycle):
    estimate = _estimate(cycle)["cents"]
    reversal = CYCLES[cycle][3]
    cents = {"none": 0, "full": -estimate, "partial": -(estimate // 2)}[reversal]
    return {"cents": cents, "coverage": reversal}


def _reconcile(cycle):
    estimate = _estimate(cycle)["cents"]
    adjustment = _adjustment(cycle)
    reversal = _reversal(cycle)["cents"]
    mode = adjustment["mode"]
    issues = []
    if adjustment["scope"] != "this cycle":
        issues.append("adjustment is for another cycle")
    if adjustment["state"] != "posted":
        issues.append("adjustment has not posted")
    if mode == "delta" and reversal:
        issues.append("delta needs the full estimate to remain")
    if mode == "replacement" and estimate + reversal:
        issues.append("replacement needs a full estimate reversal")
    total = "unresolved" if issues else str(estimate + reversal + adjustment["cents"])
    return {
        "cycle": cycle,
        "total": total,
        "basis": "; ".join(issues)
        or (f"{estimate} + ({reversal}) + ({adjustment['cents']}) cents; {mode}"),
    }


def _compare(cycle, recomputed):
    posted = CYCLES[cycle][-1]
    verdict = (
        "no supported recomputation"
        if recomputed == "unresolved"
        else "matches"
        if posted == int(recomputed)
        else "differs"
    )
    return {"posted": posted, "verdict": verdict}


def _cases(rng, count):
    for cycle in rng.sample(tuple(CYCLES), count):
        yield {"cycle": cycle}


CYCLE = Parameter(("cycle", "billing_cycle"))
SCHEMA = Schema(
    id="utility_statement_estimate_actual_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "estimate",
            ("estimate_line", "estimated_charge"),
            (
                "Read the original posted estimate.",
                "Fetch the estimated charge before true-up.",
            ),
            (CYCLE,),
        ),
        Tool(
            "adjustment",
            ("actual_adjustment", "trueup_line"),
            (
                "Read the actual adjustment and its posting state.",
                "Inspect actual line mode and cycle linkage.",
            ),
            (CYCLE,),
        ),
        Tool(
            "reversal",
            ("estimate_reversal", "estimate_offset"),
            (
                "Read offsets against the original estimate.",
                "Show how much of the estimate was reversed.",
            ),
            (CYCLE,),
        ),
        Tool(
            "reconcile",
            ("reconcile_cycle", "rebuild_cycle_charge"),
            (
                "Recompute net charge only from supported estimate and actual entries.",
                "Combine eligible lines without counting a replacement twice.",
            ),
            (CYCLE,),
        ),
        Tool(
            "compare",
            ("compare_printed_charge", "audit_cycle_total"),
            (
                "Read printed cents and compare with recomputation, or accept 'unresolved'.",
                "Check a rebuilt total against the printed statement; 'unresolved' returns the print only.",
            ),
            (CYCLE, Parameter(("recomputed", "rebuilt_cents"))),
        ),
    ),
    tasks=(
        Task(
            "original_estimate",
            (
                (
                    User(
                        (
                            "For {cycle}, show what the estimated charge was before any true-up.",
                            "What was initially posted as an estimate on {cycle}?",
                            "I only need the original estimate for {cycle}, not the actual charge.",
                        )
                    ),
                    Call("estimate"),
                    Assistant(
                        ("The original estimate posted at {result.cents} cents.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "actual_line",
            (
                (
                    User(
                        (
                            "Look up the actual adjustment on {cycle}: what kind is it and did it post here?",
                            "For {cycle}, show the actual adjustment amount, type, scope and posting state.",
                            "Inspect the true-up line for {cycle}, not the combined charge.",
                        )
                    ),
                    Call("adjustment"),
                    Assistant(
                        (
                            "The {result.mode} is {result.cents} cents, {result.state}, for {result.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "estimate_offset",
            (
                (
                    User(
                        (
                            "How much of the original estimate on {cycle} was reversed?",
                            "Find only the offset against the estimate for {cycle}.",
                            "Check whether {cycle}'s estimate was fully or partly backed out, if at all.",
                        )
                    ),
                    Call("reversal"),
                    Assistant(
                        (
                            "Reversal coverage: {result.coverage} ({result.cents} cents).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "net_charge",
            (
                (
                    User(
                        (
                            "Reconcile {cycle} without counting the estimate twice. Give a total only if supported.",
                            "Rebuild the true-up charge for {cycle}; flag any reason the lines cannot be combined.",
                            "Tell me the supported net charge on {cycle}, or why it is not reconcilable.",
                        )
                    ),
                    Call("reconcile"),
                    Assistant(
                        ("Total in cents: {result.total}. Basis: {result.basis}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_audit",
            (
                (
                    User(
                        (
                            "Rebuild {cycle} and compare it with the printed cents. Show the print even if rebuilding fails.",
                            "Audit the printed amount on {cycle} against a fresh reconciliation, if possible.",
                            "Check both the printed charge and the independently reconstructed charge on {cycle}.",
                        )
                    ),
                    Call("reconcile", save_as="calc"),
                    Call("compare", cycle="{calc.cycle}", recomputed="{calc.total}"),
                    Assistant(
                        (
                            "Charge in cents: printed {result.posted}, rebuilt {calc.total}. {result.verdict}. {calc.basis}.",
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
        ("estimate", _estimate),
        ("adjustment", _adjustment),
        ("reversal", _reversal),
        ("reconcile", _reconcile),
        ("compare", _compare),
    )
}
