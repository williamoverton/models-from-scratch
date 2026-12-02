"""Compare posted credit origins with a separate entitlement register."""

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


def _build():
    rng = Random(62983)
    invoices, origins, eligibility = {}, {}, {}
    origin_proofs, entitlement_proofs = {}, {}
    pools = {"verified": [], "ineligible": [], "conflict": []}
    numbers = rng.sample(range(10000, 99999), 900)
    refs = iter(rng.sample(range(1 << 40), len(numbers) * 4))
    for offset, number in enumerate(numbers):
        invoice = f"IV-{number}"
        left, right, source_ref, check_ref = (f"R{next(refs):010x}" for _ in range(4))
        one = rng.choice(("outage adjustment", "late migration", "welcome voucher"))
        repeat = rng.choice(("alumni rate", "member renewal benefit", "partner rate"))
        items = [(one, "one-time"), (repeat, "recurring")]
        rng.shuffle(items)
        (source_a, cadence_a), (source_b, cadence_b) = items
        amount_a, amount_b = rng.sample((4, 6, 8, 12, 15, 20, 25), 2)
        invoices[invoice] = {
            "a": left,
            "b": right,
            "usd_a": amount_a,
            "usd_b": amount_b,
        }
        evidence = {
            "ref": source_ref,
            "a": source_a,
            "b": source_b,
            "term_a": cadence_a,
            "term_b": cadence_b,
        }
        origins[left, right] = evidence
        origin_proofs[source_ref] = invoice, evidence

        # The separate entitlement feed can disagree about cadence or reject either credit.
        terms = {"one-time": "recurring", "recurring": "one-time"}
        check = {
            "ref": check_ref,
            "term_a": cadence_a,
            "term_b": cadence_b,
            "a": "eligible",
            "b": "eligible",
        }
        if offset % 3 == 1:
            check[rng.choice(("a", "b"))] = rng.choice(("not eligible", "unconfirmed"))
        elif offset % 3 == 2:
            side = rng.choice(("term_a", "term_b"))
            check[side] = terms[check[side]]
        eligibility[invoice] = check
        entitlement_proofs[check_ref] = invoice, check
        pools[_outcome(evidence, check)].append(
            {
                "invoice": invoice,
                "left": left,
                "right": right,
                "ticket": f"CS-{rng.randint(10000, 99999)}",
            }
        )
    return invoices, origins, eligibility, origin_proofs, entitlement_proofs, pools


def _outcome(origin, check):
    if (origin["term_a"], origin["term_b"]) != (check["term_a"], check["term_b"]):
        return "conflict"
    if (check["a"], check["b"]) != ("eligible", "eligible"):
        return "ineligible"
    return "verified"


INVOICES, ORIGINS, ELIGIBILITY, ORIGIN_PROOFS, ENTITLEMENT_PROOFS, POOLS = _build()


def _invoice(invoice):
    return INVOICES[invoice]


def _origins(line_a, line_b):
    return ORIGINS[line_a, line_b]


def _eligibility(invoice):
    return ELIGIBILITY[invoice]


def _policy(invoice):
    return {"one_time": "applies once", "recurring": "rechecked each renewal"}


def _note(ticket, origin_ref, check_ref):
    origin = ORIGIN_PROOFS.get(origin_ref)
    entitlement = ENTITLEMENT_PROOFS.get(check_ref)
    if origin is None or entitlement is None:
        return {"note": "not added: invalid evidence references"}
    invoice, evidence = origin
    checked_invoice, check = entitlement
    if invoice != checked_invoice or _outcome(evidence, check) != "verified":
        return {"note": "not added"}
    return {"note": "added to " + ticket}


def _cases(rng, count, *, outcome=None):
    pool = (
        [case for group in POOLS.values() for case in group]
        if outcome is None
        else POOLS[outcome]
    )
    yield from rng.sample(pool, count)


def _task(task_id, prompt, steps, reply, outcome=None):
    return Task(
        task_id,
        ((prompt, *steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


INVOICE = Parameter(("invoice", "bill_ref"))
LINES = (Parameter(("line_a", "first_credit")), Parameter(("line_b", "second_credit")))
POSTED = Call("invoice", invoice="{invoice}", save_as="posted")
FROM_POSTED = Call(
    "origins", line_a="{posted.a}", line_b="{posted.b}", save_as="source"
)
ENTITLEMENT = Call("eligibility", invoice="{invoice}", save_as="check")
NOTE = Call(
    "note",
    ticket="{ticket}",
    origin_ref="{source.ref}",
    check_ref="{check.ref}",
    save_as="receipt",
)
COMPARE = User(
    (
        "Trace both credits on {invoice}. Add a comparison to {ticket} only if both are eligible and their cadences match the entitlement register. Don't move any money.",
        "What produced the credits on {invoice}, and which recur? Note this on {ticket} only if entitlement confirms both eligibility and cadence. No ledger changes.",
        "For {ticket}, compare both {invoice} credit origins to the entitlement record. File a support note only if both credits qualify and the cadences agree.",
    )
)
ORIGIN_SUMMARY = (
    "First: {source.a} ({source.term_a}); second: {source.b} ({source.term_b})."
)

SCHEMA = Schema(
    id="support_subscription_credit_origin_comparison",
    tools=(
        Tool(
            "invoice",
            ("read_invoice_credits", "get_posted_credits"),
            (
                "Read both posted credit lines and amounts.",
                "Fetch invoice credit references in posted order.",
            ),
            (INVOICE,),
        ),
        Tool(
            "origins",
            ("find_credit_origins", "read_credit_sources"),
            (
                "Read source and cadence for an ordered pair of credit lines.",
                "Trace both credits to their independent originating records.",
            ),
            LINES,
        ),
        Tool(
            "eligibility",
            ("check_credit_entitlements", "read_credit_eligibility"),
            (
                "Read eligibility and expected cadence for both invoice credits.",
                "Fetch entitlement decisions in posted order.",
            ),
            (INVOICE,),
        ),
        Tool(
            "policy",
            ("get_credit_cadence_policy", "read_renewal_credit_rules"),
            (
                "Read general one-time and recurring credit policy.",
                "Look up how invoice credits carry into renewals.",
            ),
            (INVOICE,),
        ),
        Tool(
            "note",
            ("add_credit_comparison_note", "file_credit_support_note"),
            (
                "Annotate support with verified credit evidence; no ledger changes.",
                "Add a ticket note with confirmed origin and entitlement refs.",
            ),
            (
                Parameter(("ticket", "support_case")),
                Parameter(("origin_ref", "source_check")),
                Parameter(("check_ref", "eligibility_ref")),
            ),
        ),
    ),
    tasks=(
        _task(
            "confirmed",
            COMPARE,
            (POSTED, FROM_POSTED, ENTITLEMENT, NOTE),
            ORIGIN_SUMMARY + " Both qualify and cadences agree. Note {receipt.note}.",
            "verified",
        ),
        _task(
            "not_confirmed",
            COMPARE,
            (POSTED, FROM_POSTED, ENTITLEMENT),
            ORIGIN_SUMMARY
            + " Eligibility is {check.a} for the first and {check.b} for the second. No note added.",
            "ineligible",
        ),
        _task(
            "different_cadence",
            COMPARE,
            (POSTED, FROM_POSTED, ENTITLEMENT),
            ORIGIN_SUMMARY
            + " Entitlement lists {check.term_a}, then {check.term_b}; this disagrees. No note added.",
            "conflict",
        ),
        _task(
            "origin_only",
            User(
                (
                    "For the first credit {left} and second {right}, where did each come from? No eligibility check needed.",
                    "Trace credit lines {left} then {right} to their origin records. Which is one-time and which recurs?",
                    "Give me the source and cadence for {left} first, then {right}; don't write a case note.",
                )
            ),
            (Call("origins", line_a="{left}", line_b="{right}", save_as="source"),),
            ORIGIN_SUMMARY,
        ),
        _task(
            "eligibility_only",
            User(
                (
                    "Does entitlement say either credit on {invoice} is ineligible? Use posted order.",
                    "For {invoice}, check if its first and second credits qualify, not whether they posted.",
                    "Read the eligibility decision on each {invoice} credit in invoice order.",
                )
            ),
            (ENTITLEMENT,),
            "Eligibility: first {check.a}; second {check.b}.",
        ),
        _task(
            "policy_only",
            User(
                (
                    "What is the general carryforward policy for one-time versus recurring credits on {invoice}?",
                    "For {invoice}, explain the cadence rule. I don't need a check on the individual credit lines.",
                    "How does the rule classify one-use and recurring credits at renewal for {invoice}?",
                )
            ),
            (Call("policy", invoice="{invoice}", save_as="policy"),),
            "A one-time credit {policy.one_time}; recurring eligibility is {policy.recurring}.",
        ),
        _task(
            "posted_amounts",
            User(
                (
                    "What dollar amounts actually posted as credits on {invoice}, in order?",
                    "For {invoice}, give me the first and second posted credit amounts. I don't need their origin.",
                    "Read the amounts of both credit lines on {invoice}; don't infer entitlement from posting.",
                )
            ),
            (POSTED,),
            "Posted credits: first ${posted.usd_a}, second ${posted.usd_b}.",
        ),
        _task(
            "no_ticket",
            User(
                (
                    "Compare the origins of both credits on {invoice}. We might want a note later, but I don't have a ticket yet.",
                    "Trace the two {invoice} credits and tell me how often they apply before I decide whether to file a note.",
                    "What accounts for the two {invoice} credits? Don't put it on a support case until I give you one.",
                )
            ),
            (POSTED, FROM_POSTED),
            ORIGIN_SUMMARY + " I didn't file a note.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("invoice", _invoice),
        ("origins", _origins),
        ("eligibility", _eligibility),
        ("policy", _policy),
        ("note", _note),
    )
}
