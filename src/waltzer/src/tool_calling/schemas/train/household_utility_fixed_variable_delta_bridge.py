"""Attribute a toy bill delta under either order without changing the total."""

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
    rng = Random(618769)
    for ref in rng.sample(range(100000, 999999), 512):
        old = (rng.randint(60, 360), rng.randint(3, 24), rng.randint(8, 75))
        new = tuple(
            value + rng.randint(-step, step) for value, step in zip(old, (40, 2, 6))
        )
        f0, r0, q0 = old
        f1, r1, q1 = new
        ledger = (f0 + r0 * q0, f1 + r1 * q1 + rng.choice((0, 0, 0, -5, 8)))
        yield f"B{ref}", (old, new, ledger)


_BILLS = dict(_fixtures())


def _inputs(bill):
    old, new, _ = _BILLS[bill]
    return {
        "old": f"{old[0]}¢ fixed, {old[1]}¢/unit, {old[2]} units",
        "new": f"{new[0]}¢ fixed, {new[1]}¢/unit, {new[2]} units",
    }


def _bridge(bill, order):
    (f0, r0, q0), (f1, r1, q1), _ = _BILLS[bill]
    df, dr, dq = f1 - f0, r1 - r0, q1 - q0
    rate_first = (dr * q0, dq * r1)
    usage_first = (dr * q1, dq * r0)
    options = {
        "rate-first": (rate_first,),
        "usage-first": (usage_first,),
        "both": (rate_first, usage_first),
    }
    return {
        "fixed": f"{df:+}",
        "delta": str(df + sum(rate_first)),
        "allocation": "; ".join(
            f"rate {rate:+}, usage {usage:+}" for rate, usage in options[order]
        ),
    }


def _interaction(bill):
    (_, r0, q0), (_, r1, q1), _ = _BILLS[bill]
    return {"term": str((r1 - r0) * (q1 - q0))}


def _fixed(bill):
    (f0, _, _), (f1, _, _), _ = _BILLS[bill]
    return {"change": f"{f0}¢ → {f1}¢ ({f1 - f0:+}¢)"}


def _audit(bill, delta):
    _, _, (older, newer) = _BILLS[bill]
    posted = newer - older
    observed = int(delta)
    status = (
        "agrees"
        if observed == posted
        else f"differs by {posted - observed:+}¢ (ledger minus model)"
    )
    return {"ledger": posted, "status": status}


def _cases(rng, count):
    for bill in rng.sample(tuple(_BILLS), count):
        yield {"bill": bill}


_BILL = Parameter(("bill", "worksheet"))
_ONE = Assistant(
    (
        "Fixed {result.fixed}; {result.allocation}. Total change {result.delta}¢; all contributions are in cents.",
    )
)

SCHEMA = Schema(
    "household_utility_fixed_variable_delta_bridge",
    (
        Tool(
            "inputs",
            ("read_bill_inputs", "period_inputs"),
            (
                "Read old and new fixed fee, unit rate and usage.",
                "Show raw model inputs for both bills.",
            ),
            (_BILL,),
        ),
        Tool(
            "bridge",
            ("allocate_bill_delta", "bill_change_bridge"),
            (
                "Decompose new minus old: rate-first, usage-first, or both.",
                "Split fixed, rate and usage under rate-first, usage-first, or both.",
            ),
            (_BILL, Parameter(("order", "convention"))),
        ),
        Tool(
            "interaction",
            ("compute_cross_term", "rate_usage_interaction"),
            (
                "Compute rate change times usage change.",
                "Return the interaction shifted by order.",
            ),
            (_BILL,),
        ),
        Tool(
            "fixed",
            ("compare_fixed_fees", "standing_charge_delta"),
            ("Compare fixed fees only.", "Show standing charges and their difference."),
            (_BILL,),
        ),
        Tool(
            "audit",
            ("compare_posted_delta", "reconcile_bill_bridge"),
            (
                "Check a supplied model delta against separate posted totals.",
                "Compare modeled change to the independent ledger.",
            ),
            (_BILL, Parameter(("delta", "modeled_cents"))),
        ),
    ),
    (
        Task(
            "inspect_inputs",
            (
                (
                    User(
                        (
                            "Read the source inputs behind {bill}; I'm not asking for a decomposition.",
                            "List the old and new fees, rates and unit counts at {bill}.",
                            "What numbers went into the model for bill {bill}?",
                        )
                    ),
                    Call("inputs"),
                    Assistant(("Old: {result.old}. New: {result.new}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rate_then_usage",
            (
                (
                    User(
                        (
                            "Bridge {bill}'s change by applying the rate change before the usage change.",
                            "For {bill}, split the delta rate-first; report the fixed portion separately.",
                            "Hold old usage while changing the rate for {bill}, then change usage. What did each contribute?",
                        )
                    ),
                    Call("bridge", bill="{bill}", order="rate-first"),
                    _ONE,
                ),
            ),
            _cases,
        ),
        Task(
            "usage_then_rate",
            (
                (
                    User(
                        (
                            "Bridge {bill}'s change by applying the usage change before the rate change.",
                            "Use the usage-first convention to explain bill {bill}'s fixed and variable change.",
                            "Change usage at the old price first for {bill}, then move to the new price. Give the contributions.",
                        )
                    ),
                    Call("bridge", bill="{bill}", order="usage-first"),
                    _ONE,
                ),
            ),
            _cases,
        ),
        Task(
            "both_orders",
            (
                (
                    User(
                        (
                            "Show both bridges for {bill} side by side and explain what moves between rate and usage.",
                            "For {bill}, compare rate-first with usage-first and quantify the shifted interaction.",
                            "How do the two order conventions change attribution in {bill}? Give the splits and cross term.",
                        )
                    ),
                    Call("bridge", bill="{bill}", order="both"),
                    Call("interaction", save_as="cross", bill="{bill}"),
                    Assistant(
                        (
                            "Fixed {result.fixed}¢; rate-first then usage-first (cents): {result.allocation}. "
                            "Moving to usage-first adds {cross.term}¢ to rate and subtracts it from usage. Total change stays {result.delta}¢.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "interaction_only",
            (
                (
                    User(
                        (
                            "Just give the signed rate-times-usage interaction for {bill}.",
                            "What's the rate change multiplied by the usage change in {bill}?",
                            "For {bill}, quantify the cross term, not the whole decomposition.",
                        )
                    ),
                    Call("interaction"),
                    Assistant(("The interaction is {result.term}¢.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unapproved_fixed_adjustment",
            (
                (
                    User(
                        (
                            "I might revise {bill}'s standing charge. Check the old and new fixed fees first; no replacement amount yet.",
                            "Before I decide whether to revise the fixed line in {bill}, tell me how it changed.",
                            "Can you look up just the fixed fee change for {bill}? I haven't decided on an adjustment.",
                        )
                    ),
                    Call("fixed"),
                    Assistant(("Fixed fee: {result.change}. No adjustment made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_posted_change",
            (
                (
                    User(
                        (
                            "Build a rate-first bridge for {bill} and reconcile its total with the posted ledger change.",
                            "For {bill}, compare the rate-first modeled delta to the independently posted change.",
                            "Check whether {bill}'s rate-first bridge sums to the same change as the separate ledger.",
                        )
                    ),
                    Call("bridge", bill="{bill}", order="rate-first"),
                    Call(
                        "audit", save_as="check", bill="{bill}", delta="{result.delta}"
                    ),
                    Assistant(
                        (
                            "Rate-first bridge (cents): fixed {result.fixed}, {result.allocation}. Modeled change {result.delta}¢. "
                            "Ledger change {check.ledger}¢; it {check.status}.",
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
    name: (direct_case, resolve)
    for name, resolve in (
        ("inputs", _inputs),
        ("bridge", _bridge),
        ("interaction", _interaction),
        ("fixed", _fixed),
        ("audit", _audit),
    )
}
