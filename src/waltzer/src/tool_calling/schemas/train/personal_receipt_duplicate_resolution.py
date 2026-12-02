from datetime import date, timedelta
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


def _receipts(batch):
    rng = Random(f"receipts:{batch}")
    first = str(rng.randrange(1000, 4000))
    second = first if rng.randrange(2) else str(rng.randrange(4000, 8000))
    amount = rng.choice(("8.50", "14.25", "22.90", "36.00", "48.75"))
    shop = rng.choice(
        ("Hearth Market", "Oak Pharmacy", "Cedar Books", "Bayside Bakery")
    )
    day = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
    return first, second, amount, shop, day.isoformat()


def _refund(batch):
    rng = Random(f"refund:{batch}")
    return str(rng.randrange(8000, 10000)) if rng.randrange(3) else "none"


def cases(rng, count):
    for _ in range(count):
        yield {"batch": f"RB-{rng.randrange(10000, 100000)}"}


def refund_cases(rng, count):
    for case in cases(rng, count):
        merchant = refund_receipt(case["batch"])
        posted = card_activity(case["batch"])
        if merchant["issued"] == "none":
            finding = "No merchant refund is on file"
        elif (
            merchant["issued"] == posted["credit"]
            and merchant["value"] == posted["value"]
        ):
            finding = "The issued refund matches the posted card credit"
        else:
            finding = "The issued refund has no matching posted credit"
        yield {**case, "refund_finding": finding}


def _cleanup_cases(rng, count, confirmed):
    while count:
        case = next(cases(rng, 1))
        pair = receipt_pair(case["batch"])
        debit = card_activity(case["batch"])["debits"]
        if (pair["original_ref"] == pair["imported_ref"] == debit) == confirmed:
            yield case
            count -= 1


def import_cases(rng, count):
    yield from _cleanup_cases(rng, count, confirmed=True)


def unchanged_import_cases(rng, count):
    yield from _cleanup_cases(rng, count, confirmed=False)


def receipt_pair(batch):
    first, second, amount, shop, day = _receipts(batch)
    return {
        "shop": shop,
        "day": day,
        "each": amount,
        "refs": f"{first}/{second}",
        "original": f"{batch}-A",
        "original_ref": first,
        "imported": f"{batch}-B",
        "imported_ref": second,
    }


def card_activity(batch):
    first, second, amount, *_ = _receipts(batch)
    rng = Random(f"card:{batch}")
    charges = first if first == second else f"{first}/{second}"
    if rng.randrange(6) == 0:
        charges = f"{first}/9999"  # An independently unmatched debit needs review.
    credit = _refund(batch) if rng.randrange(3) else "none"
    return {
        "debits": charges,
        "credit": credit,
        "value": amount if credit != "none" else "0.00",
    }


def refund_receipt(batch):
    ref = _refund(batch)
    return {"issued": ref, "value": _receipts(batch)[2] if ref != "none" else "0.00"}


def reconcile(receipt_refs, debit_refs, credit_ref):
    a, b = receipt_refs.split("/")
    debits = debit_refs.split("/")
    if sorted({a, b}) != sorted(debits):
        finding = (
            "receipt and debit references don't reconcile; leave both entries unchanged"
        )
    elif a == b:
        finding = "two imports of one purchase; count the debit once"
    else:
        finding = "two distinct purchases at the same price; keep both entries"
    credit = (
        "no posted credit"
        if credit_ref == "none"
        else f"posted credit {credit_ref} is separate from duplicate detection"
    )
    return f"{finding}; {credit}"


def suppress_import(batch, keep, suppress):
    pair = receipt_pair(batch)
    debits = card_activity(batch)["debits"]
    a, b = pair["refs"].split("/")
    if (
        (keep, suppress) != (pair["original"], pair["imported"])
        or a != b
        or debits != a
    ):
        return (
            "No change: both records must point to the same independently matched debit"
        )
    return f"Suppressed {suppress} from receipt totals, keeping {keep}; card activity unchanged"


_PAIR = Call("pair", save_as="receipts", batch="{batch}")
_CARD = Call("card", save_as="statement", batch="{batch}")
_REFUND = Call("refund", save_as="merchant", batch="{batch}")
_COMPARE = Call(
    "reconcile",
    receipt_refs="{receipts.refs}",
    debit_refs="{statement.debits}",
    credit_ref="{statement.credit}",
)
_CLEANUP = User(
    (
        "For {batch}, keep the original and exclude the imported copy only if both match one card debit.",
        "Remove the second import in {batch} from totals if the statement confirms it's the same purchase. Keep the first.",
        "In {batch}, suppress the imported copy only after confirming that both rows cover one posted debit; retain the original.",
    )
)

SCHEMA = Schema(
    id="personal_receipt_duplicate_resolution",
    offer_all_tools=True,
    tools=(
        Tool(
            "pair",
            ("read_receipt_pair", "lookup_imported_receipts"),
            (
                "Read both receipt rows and their payment references.",
                "Find the two receipt imports for a review batch.",
            ),
            (Parameter(("batch", "review_id")),),
        ),
        Tool(
            "card",
            ("read_card_postings", "lookup_card_activity"),
            (
                "Return posted debit references and any credit for this batch.",
                "Read the independent card statement for the batch.",
            ),
            (Parameter(("batch", "statement_group")),),
        ),
        Tool(
            "refund",
            ("read_merchant_refund", "lookup_refund_slip"),
            (
                "Look up issued merchant credit evidence.",
                "Read the refund slip, not the posted bank credit.",
            ),
            (Parameter(("batch", "receipt_group")),),
        ),
        Tool(
            "reconcile",
            ("classify_receipt_matches", "compare_receipt_debits"),
            (
                "Compare receipt and debit references; account for posted credit separately.",
                "Classify repeated imports against card activity without editing.",
            ),
            (
                Parameter(("receipt_refs", "receipt_payments")),
                Parameter(("debit_refs", "card_debits")),
                Parameter(("credit_ref", "posted_credit")),
            ),
        ),
        Tool(
            "suppress",
            ("suppress_duplicate_import", "exclude_verified_receipt_copy"),
            (
                "Exclude the specified import only if both rows match one posted debit.",
                "Keep one receipt and hide its verified copy from totals.",
            ),
            (
                Parameter(("batch", "review_id")),
                Parameter(("keep", "retain_row")),
                Parameter(("suppress", "duplicate_row")),
            ),
        ),
    ),
    tasks=(
        Task(
            "receipt_evidence",
            (
                (
                    User(
                        (
                            "Show the receipt rows and references in {batch}; I'm not asking for a statement check.",
                            "Which shop, day, price and payment references do the two imports in {batch} show?",
                            "Pull the two receipts in {batch}. I only want the receipt-side evidence.",
                        )
                    ),
                    _PAIR,
                    Assistant(
                        (
                            "Both receipts show {receipts.shop}, {receipts.day}, ${receipts.each} each. "
                            "Original row {receipts.original}: payment reference {receipts.original_ref}. "
                            "Imported row {receipts.imported}: payment reference {receipts.imported_ref}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "statement_evidence",
            (
                (
                    User(
                        (
                            "Which actual debits and any refund posted for {batch}? Go by the card statement.",
                            "Read the bank-side activity for receipt batch {batch}; ignore the import totals.",
                            "Give me the posted debit references and any credit for {batch}, not the receipt copies.",
                        )
                    ),
                    _CARD,
                    Assistant(
                        (
                            "Posted debits: {statement.debits}. Posted credit reference: {statement.credit}; amount ${statement.value}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "receipt_reconciliation",
            (
                (
                    User(
                        (
                            "Do the matching amounts in {batch} mean a duplicate or two purchases? Check the card and note any credit.",
                            "Compare the receipts and posted card activity for {batch}; classify the entries without changing them.",
                            "Review {batch} against the statement. Should both receipts count, and did a credit post?",
                        )
                    ),
                    _PAIR,
                    _CARD,
                    _COMPARE,
                    Assistant(("For {batch}: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "refund_evidence",
            (
                (
                    User(
                        (
                            "For {batch}, compare the merchant refund slip with the credit that actually posted.",
                            "Check whether any merchant refund on {batch} is reflected on the card; don't change the imports.",
                            "I'm following the refund on {batch}, not a duplicate receipt. Show issued and posted evidence side by side.",
                        )
                    ),
                    _REFUND,
                    _CARD,
                    Assistant(
                        (
                            "{refund_finding}. Merchant: {merchant.issued} (${merchant.value}); "
                            "card: {statement.credit} (${statement.value}).",
                        )
                    ),
                ),
            ),
            refund_cases,
        ),
        Task(
            "import_cleanup",
            (
                (
                    _CLEANUP,
                    _PAIR,
                    _CARD,
                    Call(
                        "suppress",
                        batch="{batch}",
                        keep="{receipts.original}",
                        suppress="{receipts.imported}",
                    ),
                    Assistant(("{result}.",)),
                ),
            ),
            import_cases,
            case_count=88,
        ),
        Task(
            "import_cleanup_unchanged",
            (
                (
                    _CLEANUP,
                    _PAIR,
                    _CARD,
                    _COMPARE,
                    Assistant(("No receipts removed: {result}.",)),
                ),
            ),
            unchanged_import_cases,
            case_count=87,
        ),
        Task(
            "cleanup_intake",
            (
                (
                    User(
                        (
                            "Something looks off in receipt batch {batch}. Start by showing me both rows; don't change anything yet.",
                            "Before I decide whether to clean up {batch}, which two records are involved?",
                            "Take a first look at the imports in {batch}. I haven't decided what should be removed.",
                        )
                    ),
                    _PAIR,
                    Assistant(
                        (
                            "{receipts.original} and {receipts.imported} are both ${receipts.each}; references {receipts.refs}. "
                            "I haven't removed anything.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "pair": (direct_case, receipt_pair),
    "card": (direct_case, card_activity),
    "refund": (direct_case, refund_receipt),
    "reconcile": (direct_case, reconcile),
    "suppress": (direct_case, suppress_import),
}
