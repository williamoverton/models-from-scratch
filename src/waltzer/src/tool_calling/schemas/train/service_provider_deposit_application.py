"""Reconcile a fictional service deposit without charging or posting a payment."""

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


TERMS = (
    "Settled deposit credits the service subtotal.",
    "Booking fee is separate and does not credit the service subtotal.",
    "A booking payment is required; treatment on the final bill is not specified.",
)


def _agreement(job):
    return {"term": Random(f"signed terms {job}").choice(TERMS)}


def _paid_amount(job):
    return Random(f"settled booking amount {job}").randrange(2, 13) * 25


def _service_price(job):
    return Random(f"approved service price {job}").randrange(14, 43) * 25


def _ledger(job):
    rng = Random(f"receipt reference {job}")
    return {"receipt": f"R{rng.randrange(10000, 99999)}", "paid": _paid_amount(job)}


def _quote(job):
    return {"subtotal": _service_price(job)}


def _preview(job):
    # The export records its own posting state and can predate a quote revision.
    rng = Random(f"invoice export {job}")
    subtotal = _service_price(job) + rng.choice((0, 0, 0, 50))
    return {"due": subtotal - (_paid_amount(job) if rng.getrandbits(1) else 0)}


def _credit_draft(job, receipt, credit):
    payment = _ledger(job)
    if _agreement(job)["term"] != TERMS[0] or (receipt, credit) != (
        payment["receipt"],
        str(payment["paid"]),
    ):
        return {"status": "not drafted"}
    return {"due": _quote(job)["subtotal"] - payment["paid"], "status": "unposted"}


def _cases(rng, count, *, term=None):
    for _ in range(count):
        while True:
            job = f"J{rng.randrange(100000, 999999)}"
            if term is None or _agreement(job)["term"] == term:
                yield {"job": job}
                break


JOB = Parameter(("job", "work_order"))
STAGE = User(
    (
        "For {job}, draft a credit only if the signed terms apply the paid deposit. If it's a fee or unclear, leave it alone. Do not charge or post anything.",
        "Review the booking payment for {job}. If the agreement clearly credits it, prepare an unposted credit; otherwise just explain why. No charging.",
        "Can you draft a deposit credit for {job} if the signed language and receipt support it? Leave separate fees and unclear terms alone. Don't post or collect anything.",
    )
)
AGREEMENT = Call("agreement", job="{job}", save_as="terms")
LEDGER = Call("ledger", job="{job}", save_as="receipt_record")
QUOTE = Call("quote", job="{job}", save_as="service")


def _audit_cases(rng, count, *, matches):
    for _ in range(count):
        while True:
            job = f"J{rng.randrange(100000, 999999)}"
            term = _agreement(job)["term"]
            if term == TERMS[2]:
                continue
            due = _quote(job)["subtotal"] - (
                _ledger(job)["paid"] if term == TERMS[0] else 0
            )
            if (_preview(job)["due"] == due) == matches:
                yield {"job": job, "expected": due}
                break


AUDIT = User(
    (
        "For {job}, does the invoice preview agree with the signed terms, paid receipt and quote? Check it without making changes.",
        "Audit the amount due in {job}'s invoice preview against the signed agreement and payment. Leave the invoice alone.",
        "Compare the saved invoice preview for {job} with the balance supported by the signed terms, receipts and approved quote. Read only.",
    )
)
PREVIEW = Call("preview", job="{job}", save_as="invoice")

SCHEMA = Schema(
    id="service_provider_deposit_application",
    offer_all_tools=True,
    tools=(
        Tool(
            "agreement",
            ("read_service_agreement", "signed_terms"),
            (
                "Read signed booking payment terms.",
                "Find how the signed agreement treats the payment.",
            ),
            (JOB,),
        ),
        Tool(
            "ledger",
            ("read_payment_receipt", "settled_payment"),
            (
                "Find the settled receipt and paid USD amount.",
                "Read the booking payment ledger entry.",
            ),
            (JOB,),
        ),
        Tool(
            "quote",
            ("read_approved_quote", "service_subtotal"),
            (
                "Read approved service subtotal before credits.",
                "Get the quoted service price in USD.",
            ),
            (JOB,),
        ),
        Tool(
            "preview",
            ("read_invoice_preview", "saved_invoice_due"),
            (
                "Read the amount due in the saved invoice preview.",
                "Look up the invoice export's preview balance.",
            ),
            (JOB,),
        ),
        Tool(
            "draft",
            ("draft_deposit_credit", "stage_booking_credit"),
            (
                "Draft an unposted USD deposit credit from a receipt; never charge.",
                "Stage a receipt credit with no posting or payment collection.",
            ),
            (
                JOB,
                Parameter(("receipt", "receipt_ref")),
                Parameter(("credit", "credit_usd")),
            ),
        ),
    ),
    tasks=(
        Task(
            "review_credit",
            (
                (
                    STAGE,
                    AGREEMENT,
                    LEDGER,
                    Call(
                        "draft",
                        job="{job}",
                        receipt="{receipt_record.receipt}",
                        credit="{receipt_record.paid}",
                    ),
                    Assistant(
                        (
                            "I drafted the ${receipt_record.paid} receipt credit. The draft balance is ${result.due}; nothing was posted or charged.",
                        )
                    ),
                ),
            ),
            partial(_cases, term=TERMS[0]),
        ),
        Task(
            "review_fee",
            (
                (
                    STAGE,
                    AGREEMENT,
                    Assistant(
                        (
                            "The signed terms make this a separate booking fee, not a credit against the service. I did not draft or charge anything.",
                        )
                    ),
                ),
            ),
            partial(_cases, term=TERMS[1]),
        ),
        Task(
            "review_unclear",
            (
                (
                    STAGE,
                    AGREEMENT,
                    Assistant(
                        (
                            "The signed terms don't say whether the payment reduces the service bill. Please confirm that in writing before applying a credit. Nothing changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, term=TERMS[2]),
        ),
        Task(
            "terms_only",
            (
                (
                    User(
                        (
                            "How do the signed terms for {job} describe the booking payment? Just quote the clause.",
                            "Read me the signed payment language for {job}, not the ledger.",
                            "What's the booking payment clause in the signed agreement for {job}?",
                        )
                    ),
                    AGREEMENT,
                    Assistant(('The signed clause reads: "{terms.term}"',)),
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
                            "Which settled receipt and amount are on file for {job}?",
                            "I need the receipt ID and the amount received on {job}, not the balance.",
                            "Look up the paid booking entry for {job}: reference and dollars, please.",
                        )
                    ),
                    LEDGER,
                    Assistant(
                        (
                            "Receipt {receipt_record.receipt} records ${receipt_record.paid} paid.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_only",
            (
                (
                    User(
                        (
                            "What's the approved service subtotal for {job} before any credit?",
                            "Pull {job}'s approved quote subtotal, ignoring the booking payment.",
                            "Just give me the quoted service price for {job}, before deductions.",
                        )
                    ),
                    QUOTE,
                    Assistant(
                        (
                            "The approved service subtotal is ${service.subtotal} before credits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_match",
            (
                (
                    AUDIT,
                    AGREEMENT,
                    LEDGER,
                    QUOTE,
                    PREVIEW,
                    Assistant(
                        (
                            "The supported balance is ${expected}, matching the saved preview. Nothing changed.",
                        )
                    ),
                ),
            ),
            partial(_audit_cases, matches=True),
        ),
        Task(
            "audit_mismatch",
            (
                (
                    AUDIT,
                    AGREEMENT,
                    LEDGER,
                    QUOTE,
                    PREVIEW,
                    Assistant(
                        (
                            "The preview shows ${invoice.due}, but the signed terms, quote and receipt support ${expected}. I left it unchanged for review.",
                        )
                    ),
                ),
            ),
            partial(_audit_cases, matches=False),
        ),
        Task(
            "audit_unclear",
            (
                (
                    AUDIT,
                    AGREEMENT,
                    LEDGER,
                    QUOTE,
                    PREVIEW,
                    Assistant(
                        (
                            "The saved preview says ${invoice.due}, but the agreement doesn't specify whether to deduct the payment. I can't verify the balance until the terms are clarified.",
                        )
                    ),
                ),
            ),
            partial(_cases, term=TERMS[2]),
        ),
    ),
)

SIMULATIONS = {
    "agreement": (direct_case, _agreement),
    "ledger": (direct_case, _ledger),
    "quote": (direct_case, _quote),
    "preview": (direct_case, _preview),
    "draft": (direct_case, _credit_draft),
}
