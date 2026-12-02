"""Reconcile fictional reimbursable outlay without moving money."""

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


POLICY = "Toy rule: only posted refunds on the approved line paid to the employee reduce eligibility."


def _fixtures():
    """Create independent posting, reimbursement and processor evidence."""
    rng = Random(16089)
    refs = iter(rng.sample(range(10000, 99999), 1200))
    cases, postings = {}, {}
    for _ in range(600):
        case, refund = (str(next(refs)) for _ in range(2))
        line, other_line = rng.sample(("seat", "room", "fare", "kit", "meal"), 2)
        approved = rng.randrange(3500, 14800, 25)
        paid = rng.randrange(500, approved, 25)
        amount = rng.randrange(400, approved + 1, 25)
        status = rng.choice(("posted", "posted", "posted", "pending"))
        recipient = rng.choice(("employee", "employee", "employer", "unknown"))
        scope = rng.choice((line, line, line, other_line))
        ledger = (scope, amount, status, recipient)
        processor = rng.choice(
            (
                ledger,
                ledger,
                (
                    scope,
                    amount,
                    "pending" if status == "posted" else "posted",
                    recipient,
                ),
                (scope, amount + 25, status, recipient),
                None,
            )
        )
        cases[case] = (line, approved, paid, rng.randrange(500, 2900, 25), refund)
        postings[refund] = (case, ledger, processor)
    return cases, postings


CASES, POSTINGS = _fixtures()


def _approved(claim):
    """Read the approved line and candidate refund reference."""
    line, approved, _, _, refund = CASES[claim]
    return {"line": line, "approved_cents": approved, "refund": refund}


def _posting(refund):
    """Read the internal refund posting without confirming processor agreement."""
    _, posting, _ = POSTINGS[refund]
    line, amount, status, recipient = posting
    return {"line": line, "cents": amount, "state": status, "recipient": recipient}


def _payouts(claim):
    """Read prior reimbursement by scope, excluding merchant credits."""
    line, _, paid, other_paid, _ = CASES[claim]
    return {"line": line, "paid_cents": paid, "other_lines_cents": other_paid}


def _position(net):
    """Distinguish outstanding eligibility from prior payout exceeding eligibility."""
    return (
        f"{net} still eligible"
        if net >= 0
        else f"already paid {-net} more than eligible"
    )


def _scenario(line, balance, record):
    """Describe the balance if this source's posting is the correct one."""
    scope, credit, status, recipient = record
    if scope != line or status != "posted" or recipient == "employer":
        return _position(balance)
    if recipient == "employee":
        return _position(balance - credit)
    return f"{_position(balance - credit)} if employee received it; otherwise {_position(balance)}"


def _reconcile(refund):
    """Compute reimbursement eligibility without treating unresolved credits as settled."""
    claim, ledger, processor = POSTINGS[refund]
    scope, credit, status, recipient = ledger
    line, approved, paid, _, _ = CASES[claim]
    balance = approved - paid
    if processor is None:
        finding = f"Processor record missing. Ledger only: {_scenario(line, balance, ledger)}; not verified."
    elif ledger != processor:
        ledger_position = _scenario(line, balance, ledger)
        processor_position = _scenario(line, balance, processor)
        conflict = _verify(refund)["finding"]
        if ledger_position == processor_position:
            finding = f"{conflict} Same balance either way: {ledger_position}."
        else:
            finding = (
                f"{conflict} If the ledger is right: {ledger_position}. "
                f"If the processor is right: {processor_position}. Don't record an adjustment yet."
            )
    elif scope != line:
        finding = f"Refund is on {scope}, not {line}; {_position(balance)}."
    elif status != "posted":
        finding = f"Refund is pending, so {_position(balance)} now."
    elif recipient == "unknown":
        finding = (
            f"Recipient unverified: {_position(balance)} if not paid to the employee; "
            f"{_position(balance - credit)} if paid to the employee. Don't record an adjustment yet."
        )
    elif recipient == "employee":
        finding = f"Deduct the {credit} posted employee refund from eligibility: {_position(balance - credit)}."
    else:
        finding = (
            f"Employer received the refund; {_position(balance)} under the toy rule."
        )
    return {"approved": approved, "paid": paid, "finding": finding}


def _verify(refund):
    """Compare the internal and independently sourced processor records."""
    _, ledger, processor = POSTINGS[refund]
    if processor is None:
        return {"finding": "No processor record; posting not verified."}
    labels = ("line", "amount", "posting state", "recipient")
    conflicts = [
        f"{label}: ledger {filed}, processor {observed}"
        for label, filed, observed in zip(labels, ledger, processor, strict=True)
        if filed != observed
    ]
    if conflicts:
        return {"finding": "Records disagree on " + "; ".join(conflicts) + "."}
    if ledger[3] == "unknown":
        return {
            "finding": f"Both report {ledger[2]} for {ledger[1]} cents on {ledger[0]}, but neither identifies the recipient."
        }
    return {
        "finding": f"Both report {ledger[2]} for {ledger[1]} cents on {ledger[0]} to the {ledger[3]}."
    }


def _cases(rng, count):
    """Sample each intent from the same varied set of claim states."""
    for claim in rng.sample(tuple(CASES), count):
        yield {"claim": claim, "refund": CASES[claim][-1]}


CLAIM = Parameter(("claim", "expense_ref"))
REFUND = Parameter(("refund", "credit_ref"))
APPROVED = Call("approved", save_as="approval", claim="{claim}")
RECONCILED = Assistant(
    (
        "Cents: {result.approved} approved, {result.paid} already reimbursed. {result.finding}",
    )
)

SCHEMA = Schema(
    id="business_expense_refund_after_partial_reimbursement",
    tools=(
        Tool(
            "approved",
            ("approved_line", "expense_scope"),
            (
                "Read the approved line and refund reference.",
                "Find the approved scope and linked credit ID.",
            ),
            (CLAIM,),
        ),
        Tool(
            "posting",
            ("refund_posting", "merchant_credit_entry"),
            (
                "Read refund line, amount, state and recipient.",
                "Show the internal merchant credit record.",
            ),
            (REFUND,),
        ),
        Tool(
            "payouts",
            ("prior_reimbursements", "expense_payment_history"),
            (
                "Read earlier employee payouts by scope.",
                "Show reimbursement amounts, not merchant credits.",
            ),
            (CLAIM,),
        ),
        Tool(
            "reconcile",
            ("refund_eligibility", "reconcile_employee_outlay"),
            (
                "Apply the toy eligibility rule after a linked refund and prior payout.",
                "Compute remaining eligibility using refund scope, posting and recipient.",
            ),
            (REFUND,),
        ),
        Tool(
            "verify",
            ("verify_refund_posting", "compare_processor_receipt"),
            (
                "Compare the internal posting with independent processor evidence.",
                "Check whether both sources agree on the credit.",
            ),
            (REFUND,),
        ),
    ),
    tasks=(
        Task(
            "approved_scope",
            (
                (
                    User(
                        (
                            "Which line was approved for claim {claim}, and what refund reference is linked?",
                            "Show the approval and candidate credit ID for {claim}; no recalculation.",
                            "Read the approved expense scope for {claim}, including its linked refund.",
                        )
                    ),
                    APPROVED,
                    Assistant(
                        (
                            "{approval.line}: {approval.approved_cents} cents approved; refund ref {approval.refund}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "posting_only",
            (
                (
                    User(
                        (
                            "What does the internal posting say about refund {refund}, including its recipient?",
                            "Show the line, amount, status and recipient on credit entry {refund}.",
                            "Pull the recorded refund details for {refund}; don't check the processor.",
                        )
                    ),
                    Call("posting", refund="{refund}"),
                    Assistant(
                        (
                            "Credit on {result.line}: {result.cents} cents, {result.state}; recipient {result.recipient}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "payout_history",
            (
                (
                    User(
                        (
                            "How much was the employee reimbursed on claim {claim}? Split the approved line from others.",
                            "Read payouts by line for {claim}, not merchant refunds.",
                            "For {claim}, show prior reimbursement, separating the approved expense from other lines.",
                        )
                    ),
                    Call("payouts", claim="{claim}"),
                    Assistant(
                        (
                            "Paid on {result.line}: {result.paid_cents} cents; other lines: {result.other_lines_cents} cents.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_claim",
            (
                (
                    User(
                        (
                            f"{POLICY} Reconcile claim {{claim}} after its partial payout. Don't change any record.",
                            f"For claim {{claim}}, find the credit and compute remaining eligibility. {POLICY}",
                            f"Check what remains eligible on {{claim}} after the prior payout and linked credit. {POLICY}",
                        )
                    ),
                    APPROVED,
                    Call("reconcile", refund="{approval.refund}"),
                    RECONCILED,
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_credit",
            (
                (
                    User(
                        (
                            f"Credit {{refund}} is my reference. Reconcile the linked employee payout. {POLICY}",
                            f"Use refund ref {{refund}} to calculate what's still eligible after reimbursement. {POLICY}",
                            f"{POLICY} Starting at {{refund}}, tell me the net eligibility without making an adjustment.",
                        )
                    ),
                    Call("reconcile", refund="{refund}"),
                    RECONCILED,
                ),
            ),
            _cases,
        ),
        Task(
            "verify_posting",
            (
                (
                    User(
                        (
                            "Does processor evidence independently confirm the internal entry for refund {refund}?",
                            "Compare both records for credit {refund} and flag any disagreement or missing evidence.",
                            "Check the ledger posting for {refund} against the processor; don't change the entry.",
                        )
                    ),
                    Call("verify", refund="{refund}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "approved": (direct_case, _approved),
    "posting": (direct_case, _posting),
    "payouts": (direct_case, _payouts),
    "reconcile": (direct_case, _reconcile),
    "verify": (direct_case, _verify),
}
