"""Explain already-posted utility activity without moving money."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)

DATE = "2025-04-17"


def _timestamp(minute):
    hour, minute = divmod(minute, 60)
    return f"{DATE} {hour:02}:{minute:02} UTC"


def _snapshot(energy, fees, payment, credit, pay_first, fees_first):
    # Independent statement projection: derive the payment's spill from the
    # opening bucket sizes instead of replaying the allocation transitions.
    if not pay_first:
        energy = max(0, energy - credit)
    pay_to_energy = max(0, payment - fees) if fees_first else payment
    pay_to_fees = payment if fees_first else max(0, payment - energy)
    return max(0, energy - pay_to_energy - (credit if pay_first else 0)), max(
        0, fees - pay_to_fees
    )


def _fixtures():
    rng = Random(64072)
    for number in rng.sample(range(10000, 99999), 768):
        energy, fees = rng.randrange(1400, 9001), rng.randrange(250, 2201)
        payment, credit = rng.randrange(500, 7201), rng.randrange(350, 3401)
        pay_time = rng.randrange(577, 903)
        credit_time = pay_time + rng.choice((-39, -13, 0, 8, 22, 47))
        cutoff = rng.choice(
            (
                pay_time - 1,
                pay_time,
                credit_time - 1,
                credit_time,
                max(pay_time, credit_time) + 29,
            )
        )
        pay_posted, credit_posted = rng.randrange(6) != 0, rng.randrange(6) != 0
        fees_first = bool(rng.randrange(2))
        approval, scope = rng.randrange(7) != 0, rng.randrange(7) != 0
        print_energy, print_fees = _snapshot(
            energy,
            fees,
            payment if pay_posted and pay_time <= cutoff else 0,
            credit if credit_posted and credit_time <= cutoff else 0,
            pay_time <= credit_time,
            fees_first,
        )
        print_fees += rng.choice((0, 0, 0, 0, 137, 269))
        yield (
            f"AC-{number}",
            (
                energy,
                fees,
                payment,
                credit,
                _timestamp(pay_time),
                _timestamp(credit_time),
                pay_posted,
                credit_posted,
                fees_first,
                approval,
                scope,
                _timestamp(cutoff),
                f"{print_energy}/{print_fees}",
            ),
        )


ACCOUNTS = dict(_fixtures())


def _policy(account):
    *_, fees_first, approval, scope, _, _ = ACCOUNTS[account]
    return {
        "payment": "fees then energy" if fees_first else "energy then fees",
        "credit": "energy only",
        "tie": "payment before credit",
        "approval": "approved" if approval else "draft",
        "scope": "applies" if scope else "other plan",
    }


def _payment(account):
    _, _, amount, _, time, _, posted, *_ = ACCOUNTS[account]
    return {"cents": amount, "time": time, "state": "posted" if posted else "pending"}


def _credit(account):
    _, _, _, amount, _, time, _, posted, *_ = ACCOUNTS[account]
    return {"cents": amount, "time": time, "state": "posted" if posted else "pending"}


def _rebuild(account, cutoff):
    (
        energy,
        fees,
        payment,
        credit,
        pay_time,
        credit_time,
        paid,
        credited,
        fees_first,
        approval,
        scope,
        _,
        _,
    ) = ACCOUNTS[account]
    opening = f"{energy}/{fees}"
    issues = []
    if not approval:
        issues.append("policy is draft")
    if not scope:
        issues.append("policy is for another plan")
    if issues:
        return {
            "buckets": "unresolved",
            "total": "unresolved",
            "basis": "; ".join(issues),
            "cutoff": cutoff,
        }
    entries = []
    excluded = []
    for kind, time, posted, amount in (
        ("payment", pay_time, paid, payment),
        ("credit", credit_time, credited, credit),
    ):
        if not posted or time > cutoff:
            excluded.append(f"{kind} {'pending' if not posted else 'after cutoff'}")
        else:
            entries.append((time, kind, amount))
    balances = [energy, fees]
    applied = []
    for _, kind, amount in sorted(
        entries, key=lambda entry: (entry[0], entry[1] == "credit")
    ):
        order = (0,) if kind == "credit" else (1, 0) if fees_first else (0, 1)
        reductions = [0, 0]
        for bucket in order:
            used = min(amount, balances[bucket])
            balances[bucket] -= used
            reductions[bucket] = used
            amount -= used
        applied.append(
            f"{kind} {reductions[0]}/{reductions[1]} applied; {amount} unused"
        )
    return {
        "buckets": f"{balances[0]}/{balances[1]}",
        "total": str(sum(balances)),
        "cutoff": cutoff,
        "basis": "; ".join([f"opening {opening}", *applied, *excluded]),
    }


def _compare(account, cutoff, buckets):
    stored_cutoff, printed = ACCOUNTS[account][-2:]
    if cutoff != stored_cutoff:
        return {"printed": "unavailable", "verdict": "no snapshot at cutoff"}
    verdict = (
        "no supported rebuild"
        if buckets == "unresolved"
        else "matches"
        if buckets == printed
        else "differs"
    )
    return {"printed": printed, "verdict": verdict}


def _cases(rng, count):
    for account in rng.sample(tuple(ACCOUNTS), count):
        yield {"account": account, "cutoff": ACCOUNTS[account][-2]}


def _by_account(*, task_id, case):
    return Decision(fields=case, arguments={"account": case["account"]})


ACCOUNT = Parameter(("account", "account_ref"))
CUTOFF = Parameter(("cutoff", "as_of"))
SCHEMA = Schema(
    id="utility_statement_payment_credit_application_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("application_order_policy", "credit_order_rule"),
            (
                "Read credit eligibility and payment priority rules.",
                "Look up bucket order, tie rule and approval.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "payment",
            ("posted_payment_entry", "receipt_status"),
            (
                "Inspect a payment entry without moving money.",
                "Read receipt cents, time and posting status.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "credit",
            ("statement_credit_entry", "credit_memo_status"),
            (
                "Read the account credit memo and posting status.",
                "Look up credit cents and its ledger timestamp.",
            ),
            (ACCOUNT,),
        ),
        Tool(
            "rebuild",
            ("rebuild_posted_balance", "explain_asof_balance"),
            (
                "Replay only posted entries through the inclusive UTC cutoff.",
                "Explain eligible balance applications at an exact cutoff; read-only.",
            ),
            (ACCOUNT, CUTOFF),
        ),
        Tool(
            "compare",
            ("compare_balance_snapshot", "audit_statement_buckets"),
            (
                "Read exact-cutoff statement buckets and compare energy/fees cents or 'unresolved'.",
                "Check rebuilt energy/fees against the retained snapshot; 'unresolved' reads it only.",
            ),
            (ACCOUNT, CUTOFF, Parameter(("buckets", "rebuilt_energy_fees"))),
        ),
    ),
    tasks=(
        Task(
            "priority_rules",
            (
                (
                    User(
                        (
                            "What are the credit and payment application rules on {account}? Don't apply anything.",
                            "Look up which buckets credit and payments can cover on {account}, including tie priority.",
                            "For {account}, read the recorded application order and whether the policy is approved and in scope.",
                        )
                    ),
                    Call("policy"),
                    Assistant(
                        (
                            "Policy: {result.approval}, scope {result.scope}. Payment: {result.payment}; credit: {result.credit}; "
                            "ties: {result.tie}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt_only",
            (
                (
                    User(
                        (
                            "Find the existing payment entry for {account}, including its status and timestamp.",
                            "Read {account}'s receipt amount, time and posting state; do not make a payment.",
                            "What does the payment record on {account} say, separate from the balance?",
                        )
                    ),
                    Call("payment"),
                    Assistant(
                        (
                            "Payment entry: {result.cents} cents, {result.state}, {result.time}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "credit_only",
            (
                (
                    User(
                        (
                            "Read the credit memo on {account} and tell me when it was logged and whether it posted.",
                            "For {account}, find credit amount, posting status and timestamp only.",
                            "What is recorded on the credit entry for {account}, separate from the payment?",
                        )
                    ),
                    Call("credit"),
                    Assistant(
                        (
                            "Credit memo: {result.cents} cents, {result.state}, {result.time}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "explain_cutoff",
            (
                (
                    User(
                        (
                            "Explain {account}'s posted balance through {cutoff}, inclusive. Do not pay anything.",
                            "Rebuild the balance on {account} as of {cutoff}; include entries stamped at the cutoff if posted.",
                            "How did the existing entries apply to {account} by {cutoff}, inclusive? Read only.",
                        )
                    ),
                    Call("rebuild"),
                    Assistant(
                        (
                            "Energy/fees: {result.buckets}; total {result.total} cents. In energy/fees cents: {result.basis}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_cutoff",
            (
                (
                    User(
                        (
                            "At {cutoff}, check {account}'s snapshot buckets against a rebuild. Show the snapshot regardless; read only.",
                            "Audit the statement split for {account} at {cutoff} against the inclusive ledger if supported.",
                            "Show the stored energy and fee balances for {account} at {cutoff} and check them against posted entries.",
                        )
                    ),
                    Call("rebuild", save_as="calc"),
                    Call(
                        "compare",
                        account="{account}",
                        cutoff="{calc.cutoff}",
                        buckets="{calc.buckets}",
                    ),
                    Assistant(
                        (
                            "Energy/fees cents: snapshot {result.printed}, rebuilt {calc.buckets}; {result.verdict}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "policy": (_by_account, _policy),
    "payment": (_by_account, _payment),
    "credit": (_by_account, _credit),
    "rebuild": (direct_case, _rebuild),
    "compare": (direct_case, _compare),
}
