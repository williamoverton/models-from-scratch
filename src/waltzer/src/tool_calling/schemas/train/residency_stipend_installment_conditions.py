"""Reconcile fictional residency installments without initiating payment."""

from datetime import date, timedelta
from itertools import product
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
    rng = Random(8107)
    checkpoints = (
        "orientation",
        "work plan",
        "studio check-in",
        "public reading",
        "closing report",
        "exit interview",
    )
    specs = list(product(range(24), checkpoints, (200, 300, 450, 600, 800, 950)))
    refs = rng.sample(range(10000, 99999), len(specs))
    receipts = rng.sample(range(1 << 36), len(specs))
    for ref, receipt, (week, milestone, amount) in zip(refs, receipts, specs):
        due = date(2027, 1, 8) + timedelta(weeks=week)
        approved = (
            due + timedelta(days=rng.choice((-10, -3, 3, 10)))
            if rng.randrange(4)
            else None
        )
        paid = rng.choice((0, 0, amount // 2, amount)) if approved else 0
        posted = max(due, approved) + timedelta(days=2) if paid else None
        settled = (
            posted + timedelta(days=rng.choice((0, 0, 2, 4)))
            if posted and rng.randrange(6)
            else None
        )
        yield (
            f"S{ref}",
            (due, milestone, amount, approved, paid, posted, settled, f"{receipt:09x}"),
        )


_RECORDS = dict(_fixtures())


def _cases(rng, count):
    for ref in rng.sample(tuple(_RECORDS), count):
        due, milestone, _, _, _, _, _, _ = _RECORDS[ref]
        cutoff = due + timedelta(days=rng.choice((-5, 0, 1, 4, 8, 13, 16)))
        yield {"installment": ref, "milestone": milestone, "as_of": cutoff.isoformat()}


def _schedule(installment):
    due, milestone, amount, *_ = _RECORDS[installment]
    return {
        "due": due.isoformat(),
        "scheduled_usd": str(amount),
        "milestone": milestone,
    }


def _milestone(installment):
    return {"approval_date": str(_RECORDS[installment][3] or "not approved")}


def _ledger(installment, as_of):
    _, _, _, _, paid, posted, _, _ = _RECORDS[installment]
    if posted and posted <= date.fromisoformat(as_of):
        return {"posted_usd": str(paid), "posting": posted.isoformat()}
    return {"posted_usd": "0", "posting": "none by cutoff"}


def _cleared(installment, as_of):
    _, _, _, _, paid, _, settled, _ = _RECORDS[installment]
    return {
        "cleared_usd": str(
            paid if settled and settled <= date.fromisoformat(as_of) else 0
        )
    }


def _preview(installment, as_of, due_date, approval_date, scheduled_usd, posted_usd):
    receipt = _RECORDS[installment][7]
    cutoff = date.fromisoformat(as_of)
    due = date.fromisoformat(due_date)
    approved = (
        date.fromisoformat(approval_date) if approval_date != "not approved" else None
    )
    if cutoff < due:
        payable, reason = 0, "not due"
    elif not approved or approved > cutoff:
        payable, reason = 0, "milestone not approved by cutoff"
    else:
        payable = int(scheduled_usd) - int(posted_usd)
        reason = "approved and due" if payable else "fully posted"
    return {"unpaid_payable_usd": str(payable), "reason": reason, "preview": receipt}


I = Parameter(("installment", "schedule_ref"))
D = Parameter(("as_of", "cutoff_date"))
SCHEDULE = Call("schedule", installment="{installment}", save_as="schedule")
MILESTONE = Call("milestone", installment="{installment}", save_as="approval")
LEDGER = Call("ledger", installment="{installment}", as_of="{as_of}", save_as="ledger")
CLEARED = Call("cleared", installment="{installment}", as_of="{as_of}", save_as="bank")
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("schedule", _schedule),
        ("milestone", _milestone),
        ("ledger", _ledger),
        ("cleared", _cleared),
        ("preview", _preview),
    )
}

SCHEMA = Schema(
    "residency_stipend_installment_conditions",
    (
        Tool(
            "schedule",
            ("read_installment_schedule", "stipend_terms"),
            (
                "Read scheduled date, amount and condition.",
                "Get promised terms, not approval or payment.",
            ),
            (I,),
        ),
        Tool(
            "milestone",
            ("read_stipend_approval", "installment_milestone"),
            (
                "Look up actual milestone approval date.",
                "Read approval evidence for the installment's condition.",
            ),
            (I,),
        ),
        Tool(
            "ledger",
            ("read_stipend_ledger", "installment_postings"),
            (
                "Read payment postings through a cutoff date.",
                "Find amount posted in the residency ledger; not bank clearance.",
            ),
            (I, D),
        ),
        Tool(
            "cleared",
            ("read_cleared_stipend", "installment_bank_total"),
            (
                "Read independent bank clearance through the cutoff.",
                "Look up settled payments, not internal ledger postings.",
            ),
            (I, D),
        ),
        Tool(
            "preview",
            ("preview_payable_balance", "forecast_installment_balance"),
            (
                "Preview the payable balance from cutoff, terms, approval and postings; no payment.",
                "Calculate a read-only payable quote from reconciled installment inputs.",
            ),
            (
                I,
                D,
                Parameter(("due_date", "scheduled_date")),
                Parameter(("approval_date", "signed_date")),
                Parameter(("scheduled_usd", "promised_usd")),
                Parameter(("posted_usd", "ledger_usd")),
            ),
        ),
    ),
    (
        Task(
            "terms",
            (
                (
                    User(
                        (
                            "For {milestone} installment {installment}, what's the promised amount and due date? Not what's been paid.",
                            "Read the schedule for {installment} ({milestone}). I only need the original date and amount.",
                            "On stipend {installment} for {milestone}, check what the agreement schedules, not the transfer history.",
                        )
                    ),
                    SCHEDULE,
                    Assistant(
                        ("Scheduled: ${schedule.scheduled_usd} on {schedule.due}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "approval_evidence",
            (
                (
                    User(
                        (
                            "Has {milestone} been approved for {installment}? Give the recorded approval date or say it's missing.",
                            "For {installment}, look up actual sign-off on {milestone}, not the date it was due.",
                            "Find the approval record for installment {installment} ({milestone}). Don't treat the schedule as evidence.",
                        )
                    ),
                    MILESTONE,
                    Assistant(("Milestone approval: {approval.approval_date}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "posted",
            (
                (
                    User(
                        (
                            "How much was posted in the ledger for {installment} ({milestone}) by {as_of}? Don't infer anything from the schedule.",
                            "Read the internal payment ledger for {milestone} installment {installment} through {as_of}, including partial payments.",
                            "By {as_of}, what amount posted for {installment} ({milestone})? Ledger only, no payment.",
                        )
                    ),
                    LEDGER,
                    Assistant(
                        (
                            "The ledger shows ${ledger.posted_usd}; posting date: {ledger.posting}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "clearance_check",
            (
                (
                    User(
                        (
                            "Verify the bank-cleared amount for {installment} ({milestone}) against internal postings as of {as_of}. Don't pay anything.",
                            "Compare actual bank clearance for {installment} ({milestone}) with the ledger through {as_of}, even if they disagree.",
                            "As of {as_of}, compare settled cash for {milestone} installment {installment} with the residency's posted total.",
                        )
                    ),
                    CLEARED,
                    LEDGER,
                    Assistant(
                        (
                            "Bank-cleared: ${bank.cleared_usd}; ledger-posted: ${ledger.posted_usd}. Only the first total is confirmed settled.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "payable_quote",
            (
                (
                    User(
                        (
                            "As of {as_of}, check the terms, approval and ledger for {installment} ({milestone}), then preview the unpaid payable amount. No payment.",
                            "Give me a read-only reconciliation for {milestone} installment {installment} on {as_of}: scheduled, posted, and still payable.",
                            "Please quote the remaining payable balance for {installment} ({milestone}) at {as_of} after checking the schedule, sign-off and payment postings. Don't pay it.",
                        )
                    ),
                    SCHEDULE,
                    MILESTONE,
                    LEDGER,
                    Call(
                        "preview",
                        installment="{installment}",
                        as_of="{as_of}",
                        due_date="{schedule.due}",
                        approval_date="{approval.approval_date}",
                        scheduled_usd="{schedule.scheduled_usd}",
                        posted_usd="{ledger.posted_usd}",
                        save_as="quote",
                    ),
                    Assistant(
                        (
                            "Scheduled ${schedule.scheduled_usd} on {schedule.due}; posted ${ledger.posted_usd}; unpaid payable ${quote.unpaid_payable_usd} ({quote.reason}). Preview {quote.preview}; no payment.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
