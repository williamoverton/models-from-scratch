"""Carry garden fee credits forward only to the authorized assessment."""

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


def _ref(value):
    return f"{value:08x}"


_RECIPIENTS = tuple(_ref(n) for n in Random("fee-accounts").sample(range(2**32), 8))
_SEASONS = ("2026 autumn", "2027 spring", "2027 autumn")
_PREVIEW_RESTRICTIONS = {
    "wrong_recipient": "The credit and assessment belong to different recipients.",
    "wrong_season": "The assessment is outside the credit's eligible season.",
    "settled": "The assessment has no unpaid balance.",
}
_PREVIEW_OUTCOMES = ("partial_apply", "full_apply", *_PREVIEW_RESTRICTIONS)


def credit(credit_id):
    rng = Random(f"carryforward:{credit_id}")
    return {
        "recipient": rng.choice(_RECIPIENTS),
        "eligible_season": rng.choice(_SEASONS),
        "available": rng.randrange(5, 81, 5),
    }


def assessment(assessment_id):
    rng = Random(f"assessment:{assessment_id}")
    return {
        "recipient": rng.choice(_RECIPIENTS),
        "season": rng.choice(_SEASONS),
        "due": rng.choice((0, 0, *range(5, 101, 5))),
    }


def _outcome(funds, bill):
    if funds["recipient"] != bill["recipient"]:
        return "wrong_recipient"
    if funds["eligible_season"] != bill["season"]:
        return "wrong_season"
    if bill["due"] == 0:
        return "settled"
    return "partial_apply" if funds["available"] > bill["due"] else "full_apply"


def apply_credit(credit_id, assessment_id, amount):
    funds, bill = credit(credit_id), assessment(assessment_id)
    allowed = min(funds["available"], bill["due"])
    if (
        _outcome(funds, bill) not in ("partial_apply", "full_apply")
        or int(amount) != allowed
    ):
        return {"status": "refused"}
    return {
        "status": "posted",
        "applied": allowed,
        "credit_left": funds["available"] - allowed,
        "due_left": bill["due"] - allowed,
    }


def _posting(posting_id):
    rng = Random(f"posting-index:{posting_id}")
    target, neighbor = (_ref(n) for n in rng.sample(range(2**32), 2))
    return target, neighbor, rng.randrange(10, 86, 5)


def authorization(posting_id):
    target, _, amount = _posting(posting_id)
    return {"assessment": target, "amount": amount}


def journal(posting_id):
    target, neighbor, amount = _posting(posting_id)
    rng = Random(f"settlement-log:{posting_id}")
    return {
        "assessment": rng.choice((target, target, neighbor)),
        "amount": rng.choice((amount, amount, rng.randrange(10, 86, 5))),
    }


def _cases(branch):
    def cases(rng, count):
        seen = set()
        while len(seen) < count:
            if branch.startswith("audit_"):
                ref = _ref(rng.getrandbits(32))
                fields = {"posting_id": ref}
                if (journal(ref) == authorization(ref)) != (branch == "audit_match"):
                    continue
            else:
                credit_id, assessment_id = (
                    _ref(n) for n in rng.sample(range(2**32), 2)
                )
                ref = assessment_id if branch == "balance" else credit_id
                funds, bill = credit(credit_id), assessment(assessment_id)
                outcome = _outcome(funds, bill)
                if branch == "preview":
                    if outcome != _PREVIEW_OUTCOMES[len(seen) % len(_PREVIEW_OUTCOMES)]:
                        continue
                    if (
                        outcome == "wrong_recipient"
                        and funds["eligible_season"] != bill["season"]
                    ):
                        continue
                    if (
                        outcome in ("wrong_recipient", "wrong_season")
                        and not bill["due"]
                    ):
                        continue
                elif (
                    branch not in ("balance", "missing_assessment")
                    and branch != outcome
                ):
                    continue
                reason = (
                    _PREVIEW_RESTRICTIONS.get(outcome) if branch == "preview" else None
                )
                applied = 0 if reason else min(funds["available"], bill["due"])
                fields = {
                    "credit_id": credit_id,
                    "assessment_id": assessment_id,
                    "amount": str(applied),
                    "credit_left": funds["available"] - applied,
                    "due_left": bill["due"] - applied,
                }
                if branch == "preview":
                    fields["preview_result"] = f"{reason} " if reason else ""
            if ref not in seen:
                seen.add(ref)
                yield fields

    return cases


_APPLY = User(
    (
        "Apply as much of credit {credit_id} as eligible to assessment {assessment_id} only. Keep any remainder on the credit.",
        "Use credit {credit_id} on assessment {assessment_id} if the recipient and season qualify. Don't move any excess elsewhere.",
        "Go ahead with the largest eligible carryforward from {credit_id} to {assessment_id}; leave anything unused on account.",
    )
)
_PREVIEW = User(
    (
        "How much of {credit_id} could go to assessment {assessment_id}, and how much would be left? Preview only.",
        "Show the proposed carryforward from credit {credit_id} to assessment {assessment_id}; don't post it.",
        "Dry run using {credit_id} for {assessment_id}. Tell me the amount and remaining credit without applying it.",
    )
)
_AUDIT = User(
    (
        "Did posting {posting_id} hit the authorized assessment for the authorized amount? Check both records.",
        "Compare the journal entry and approval for {posting_id} without changing either one.",
        "Audit posting {posting_id} against its authorization: did the assessment and amount both match?",
    )
)
_FUNDS = Call("credit", save_as="funds", credit_id="{credit_id}")
_BILL = Call("assessment", save_as="bill", assessment_id="{assessment_id}")
_POST = Call(
    "apply_credit",
    save_as="receipt",
    credit_id="{credit_id}",
    assessment_id="{assessment_id}",
    amount="{amount}",
)
_JOURNAL = Call("journal", save_as="posted", posting_id="{posting_id}")
_AUTH = Call("authorization", save_as="approved", posting_id="{posting_id}")


def _task(branch, prompt, steps, answer):
    return Task(branch, ((prompt, *steps, Assistant((answer,))),), _cases(branch))


SCHEMA = Schema(
    "garden_plot_fee_credit_carryforward",
    (
        Tool(
            "credit",
            ("read_carryforward_credit", "get_plot_fee_credit"),
            (
                "Read an unused credit's amount, recipient and eligible season.",
                "Check a fee credit balance and its recipient and season restrictions.",
            ),
            (Parameter(("credit_id", "credit_ref")),),
        ),
        Tool(
            "assessment",
            ("read_fee_assessment", "get_assessment_balance"),
            (
                "Read the balance, season and recipient of one assessment.",
                "Look up a single garden fee bill and its unpaid amount.",
            ),
            (Parameter(("assessment_id", "bill_ref")),),
        ),
        Tool(
            "apply_credit",
            ("apply_assessment_credit", "post_fee_carryforward"),
            (
                "Post the specified dollar amount from a credit to an eligible assessment.",
                "Apply a dollar amount to one exact assessment and retain unused credit.",
            ),
            (
                Parameter(("credit_id", "credit_ref")),
                Parameter(("assessment_id", "bill_ref")),
                Parameter(("amount", "dollars")),
            ),
        ),
        Tool(
            "journal",
            ("get_credit_journal_entry", "read_fee_posting"),
            (
                "Read the destination and amount actually posted to the ledger.",
                "Look up a credit posting in the settlement journal.",
            ),
            (Parameter(("posting_id", "posting_ref")),),
        ),
        Tool(
            "authorization",
            ("read_posting_authorization", "get_approved_allocation"),
            (
                "Read the originally approved assessment and amount for a posting.",
                "Find the authorized credit allocation before settlement.",
            ),
            (Parameter(("posting_id", "posting_ref")),),
        ),
    ),
    (
        _task(
            "full_apply",
            _APPLY,
            (_FUNDS, _BILL, _POST),
            "Applied ${receipt.applied} to {assessment_id}. The credit is exhausted; ${receipt.due_left} remains due.",
        ),
        _task(
            "partial_apply",
            _APPLY,
            (_FUNDS, _BILL, _POST),
            "Applied ${receipt.applied} to settle {assessment_id} and kept ${receipt.credit_left} on the credit.",
        ),
        _task(
            "wrong_recipient",
            _APPLY,
            (_FUNDS, _BILL),
            "No credit applied: it belongs to {funds.recipient}, but the assessment is for {bill.recipient}.",
        ),
        _task(
            "wrong_season",
            _APPLY,
            (_FUNDS, _BILL),
            "No credit applied: it's for {funds.eligible_season}, not the assessment's {bill.season} season.",
        ),
        _task(
            "settled",
            _APPLY,
            (_FUNDS, _BILL),
            "Assessment {assessment_id} has nothing due. I left the ${funds.available} credit intact.",
        ),
        _task(
            "preview",
            _PREVIEW,
            (_FUNDS, _BILL),
            "{preview_result}Eligible credit to apply: ${amount}, leaving ${credit_left} in credit and ${due_left} due. Nothing was posted.",
        ),
        _task(
            "audit_match",
            _AUDIT,
            (_JOURNAL, _AUTH),
            "The journal matches the approval: ${posted.amount} to assessment {posted.assessment}.",
        ),
        _task(
            "audit_mismatch",
            _AUDIT,
            (_JOURNAL, _AUTH),
            "They don't match. Journal: ${posted.amount} to {posted.assessment}; approval: ${approved.amount} to {approved.assessment}.",
        ),
        _task(
            "balance",
            User(
                (
                    "What's still owed on fee assessment {assessment_id}?",
                    "Look up the unpaid balance for {assessment_id}. Don't apply any credit.",
                    "For assessment {assessment_id}, tell me the season and what's due.",
                )
            ),
            (_BILL,),
            "For {bill.season}, the outstanding amount is ${bill.due}.",
        ),
        _task(
            "missing_assessment",
            User(
                (
                    "I'd like to carry credit {credit_id} forward. What can I use it for?",
                    "Can you help apply {credit_id}? I don't have the assessment number yet.",
                    "Check carryforward credit {credit_id}; I'm not sure which bill to use.",
                )
            ),
            (_FUNDS,),
            "There's ${funds.available} for recipient {funds.recipient} in {funds.eligible_season}. Which assessment should it go to? Nothing was posted.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "credit": (direct_case, credit),
    "assessment": (direct_case, assessment),
    "apply_credit": (direct_case, apply_credit),
    "journal": (direct_case, journal),
    "authorization": (direct_case, authorization),
}
