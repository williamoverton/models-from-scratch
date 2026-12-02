"""Distinguish a repeated image from a duplicate settled fictional charge."""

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
    """Seed image evidence, card events, and separately recorded processor settlements."""
    rng = Random(43171)
    refs = iter(rng.sample(range(10000, 99999), 1200))
    uploads, reviews = {}, {}
    for _ in range(600):
        pair, review = (str(next(refs)) for _ in range(2))
        image = rng.choice(
            ("same image digest", "different image digests", "B digest missing")
        )
        first, second = rng.sample(range(2000, 9999), 2)
        amount = rng.randrange(1840, 14300, 5)
        branch = rng.choice(
            (
                "authorization",
                "void",
                "repeated_ref",
                "settled",
                "settled",
                "reversed",
                "partly_reversed",
                "other_purchase",
                "other_reversal",
            )
        )
        if branch in ("authorization", "void"):
            entry = None
        else:
            scope = "other purchase" if branch == "other_purchase" else "same purchase"
            entry = (first if branch == "repeated_ref" else second, scope, amount)
        reversed_cents = (
            amount
            if branch in ("reversed", "other_reversal")
            else rng.randrange(100, amount, 5)
            if branch == "partly_reversed"
            else 0
        )
        reversal_ref = (
            (second + 10000 if branch == "other_reversal" else second)
            if reversed_cents
            else None
        )
        ledger = ((first, "same purchase", amount), entry, reversal_ref, reversed_cents)
        # Processor evidence is kept separately and can be missing or disagree.
        processor = rng.choice(
            (
                ledger,
                ledger,
                ledger,
                None,
                (ledger[0], entry, reversal_ref, max(0, reversed_cents - 50))
                if reversed_cents
                else (
                    ledger[0],
                    (entry[0], entry[1], amount + 50)
                    if entry
                    else (second, "same purchase", amount),
                    None,
                    0,
                ),
            )
        )
        uploads[pair] = (review, image)
        reviews[review] = (
            pair,
            ledger,
            processor,
            "voided" if branch == "void" else "authorized",
        )
    return uploads, reviews


UPLOADS, REVIEWS = _fixtures()


def _image(pair):
    """Read the document comparison without inferring payment status."""
    return {"finding": UPLOADS[pair][1]}


def _link(pair):
    """Look up the transaction review linked to the upload pair."""
    return {"review": UPLOADS[pair][0]}


def _describe(entry):
    """Summarize one settlement with its ID, scope and amount."""
    if entry is None:
        return "no posted settlement"
    ref, scope, amount = entry
    return f"settlement {ref} on {scope}, {amount} cents"


def _card(review):
    """Read bank entries; distinguish authorization and scoped settlement reversals."""
    _, (first, second, target, reversed_cents), _, auth = REVIEWS[review]
    return {
        "A": _describe(first),
        "B": f"{auth}; {_describe(second)}",
        "reversal": "none posted"
        if target is None
        else f"{reversed_cents} cents against settlement {target}",
    }


def _verify(review):
    """Compare independent settlement and reversal observations for the linked review."""
    _, ledger, processor, _ = REVIEWS[review]
    if processor is None:
        return {"finding": "Processor view missing; cannot verify settlement."}
    if ledger != processor:
        differences = []
        for name, bank, source in zip(
            ("A", "B"), ledger[:2], processor[:2], strict=True
        ):
            if bank != source:
                differences.append(
                    f"{name}: bank {_describe(bank)}, processor {_describe(source)}"
                )
        if ledger[2:] != processor[2:]:
            differences.append(
                f"reversal cents: bank {ledger[3]}, processor {processor[3]}"
            )
        return {"finding": "Sources disagree on " + "; ".join(differences) + "."}
    return {
        "finding": "Sources agree on the settlement references, amounts, purchase scope and posted reversals."
    }


def _assessment(review):
    """Use exact payment identifiers and independent data to assess duplicate payment."""
    pair, ledger, processor, auth = REVIEWS[review]
    first, second, target, reversed_cents = ledger
    if ledger != processor:
        payment = (
            "Payment not confirmed: "
            + _verify(review)["finding"]
            + " Leave the claim unchanged."
        )
    elif second is None:
        payment = (
            "B's authorization was voided; no second settlement posted."
            if auth == "voided"
            else "B is only authorized, not settled. No second payment is confirmed."
        )
    elif second[0] == first[0]:
        payment = f"Both entries reference settlement {first[0]}; that is one payment."
    elif second[1] != first[1]:
        payment = "Two settlements posted, but B is for another purchase; not a duplicate of A."
    elif target == second[0] and reversed_cents == second[2]:
        payment = "A second settlement posted, but its own reversal fully offset it. No duplicate balance remains."
    else:
        net = second[2] - (reversed_cents if target == second[0] else 0)
        payment = f"Two distinct same-purchase settlements posted. Duplicate balance: {net} cents."
        if target is not None:
            payment += (
                " B's own partial reversal was deducted."
                if target == second[0]
                else " The other settlement's reversal does not offset B."
            )
    return {"documents": UPLOADS[pair][1], "payment": payment}


def _cases(rng, count):
    """Use overlapping evidence cases for document, bank, and verification intents."""
    for pair in rng.sample(tuple(UPLOADS), count):
        yield {"pair": pair, "review": UPLOADS[pair][0]}


PAIR = Parameter(("pair", "receipt_pair"))
REVIEW = Parameter(("review", "settlement_review"))
LINK = Call("link", save_as="linkage", pair="{pair}")
ASSESSMENT = Assistant(("Documents: {result.documents}. {result.payment}",))

SCHEMA = Schema(
    id="business_expense_duplicate_payment_vs_document",
    tools=(
        Tool(
            "image",
            ("receipt_digest_comparison", "compare_upload_images"),
            (
                "Check receipt image digests, not payment events.",
                "Compare uploaded copies without checking charges.",
            ),
            (PAIR,),
        ),
        Tool(
            "link",
            ("linked_settlement_review", "receipt_payment_crossref"),
            (
                "Find the payment review ID for a receipt pair.",
                "Look up the review reference linked to the uploads.",
            ),
            (PAIR,),
        ),
        Tool(
            "card",
            ("card_ledger_events", "bank_charge_history"),
            (
                "Read bank authorizations, settlements and reversals.",
                "Show bank-only charge events and their scope.",
            ),
            (REVIEW,),
        ),
        Tool(
            "verify",
            ("verify_processor_settlements", "compare_bank_and_processor"),
            (
                "Compare independent processor and bank settlement evidence.",
                "Check whether the two payment sources agree.",
            ),
            (REVIEW,),
        ),
        Tool(
            "assess",
            ("assess_duplicate_charge", "payment_vs_receipt_duplicate"),
            (
                "Separate image reuse from verified same-purchase duplicate payment.",
                "Assess repeat charges net of exact-scope posted reversals.",
            ),
            (REVIEW,),
        ),
    ),
    tasks=(
        Task(
            "image_only",
            (
                (
                    User(
                        (
                            "Do the two uploads in pair {pair} contain the same receipt image? Don't look at payments.",
                            "Compare the image digests for receipt pair {pair} only.",
                            "For attachments {pair}, check for the same image, irrespective of whether anything was paid.",
                        )
                    ),
                    Call("image", pair="{pair}"),
                    Assistant(("Image check: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_link",
            (
                (
                    User(
                        (
                            "Find the review reference linked to receipts {pair}; don't review the charges yet.",
                            "Which payment review is linked to pair {pair}? Just the cross-reference.",
                            "Look up the settlement review ID for uploads {pair}.",
                        )
                    ),
                    LINK,
                    Assistant(("Linked payment review: {linkage.review}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "bank_entries",
            (
                (
                    User(
                        (
                            "Show the bank-only events for review {review}, including authorization and reversal scope.",
                            "Read the card ledger for {review}. No processor comparison or duplicate verdict.",
                            "What did the bank record for review {review}: authorizations, settlements and reversals?",
                        )
                    ),
                    Call("card", review="{review}"),
                    Assistant(
                        ("A: {result.A}. B: {result.B}. Reversal: {result.reversal}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_sources",
            (
                (
                    User(
                        (
                            "Does the processor independently corroborate the bank on review {review}?",
                            "Compare processor and bank records for {review}, including settlement scope and reversals.",
                            "Find conflicts or missing processor evidence for payment review {review}; no edits.",
                        )
                    ),
                    Call("verify", review="{review}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "assess_pair",
            (
                (
                    User(
                        (
                            "For upload pair {pair}, is it a repeated image, a duplicate settled charge, both or neither? Inspect only.",
                            "Find the review for {pair} and distinguish image duplication from an extra posted payment.",
                            "For receipts {pair}, did we actually pay twice? Separate the document finding from the verified net charge.",
                        )
                    ),
                    LINK,
                    Call("assess", review="{linkage.review}"),
                    ASSESSMENT,
                ),
            ),
            _cases,
        ),
        Task(
            "assess_review",
            (
                (
                    User(
                        (
                            "Review {review}: decide whether there's a duplicate payment after reversals, not just a repeated image.",
                            "Use review {review} to isolate a supported duplicate charge from duplicate paperwork. Don't change records.",
                            "For settlement review {review}, give the document finding and any verified duplicate balance.",
                        )
                    ),
                    Call("assess", review="{review}"),
                    ASSESSMENT,
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "image": (direct_case, _image),
    "link": (direct_case, _link),
    "card": (direct_case, _card),
    "verify": (direct_case, _verify),
    "assess": (direct_case, _assessment),
}
