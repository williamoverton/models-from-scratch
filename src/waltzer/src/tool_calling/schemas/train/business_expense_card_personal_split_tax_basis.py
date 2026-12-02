"""Apply an explicitly fictional card split and taxable-discount rule."""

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


RULE = (
    "Toy rule: classify business taxable cents first, then prorate the taxable-only discount by taxable share; "
    "round the business discount down to cents before subtracting it."
)


def _fixtures():
    """Seed receipts, filed splits, and independent taxable allocations."""
    rng = Random(57233)
    refs = iter(rng.sample(range(10000, 99999), 1200))
    receipts, splits = {}, {}
    for _ in range(600):
        receipt, split = (str(next(refs)) for _ in range(2))
        taxable, exempt = rng.randrange(3600, 9700), rng.randrange(2000, 6800)
        discount = rng.randrange(200, taxable // 3)
        business = rng.randrange(2200, taxable + exempt - 1200)
        lo, hi = max(0, business - exempt), min(business, taxable)
        true_share = rng.randint(lo, hi)
        filed = rng.choice((true_share, true_share, None))
        alternate = rng.choice((lo, hi))
        signed = rng.choice((true_share, true_share, alternate, None))
        receipts[receipt] = (taxable, exempt, discount, split)
        splits[split] = (receipt, business, filed, signed)
    return receipts, splits


RECEIPTS, SPLITS = _fixtures()


def _bucket_totals(receipt):
    """Return the pre-discount buckets and the taxable-only discount."""
    taxable, exempt, discount, split = RECEIPTS[receipt]
    return {"taxable": taxable, "exempt": exempt, "discount": discount, "split": split}


def _filed(split):
    """Read the submitted business totals without calculating a basis."""
    _, business, filed, _ = SPLITS[split]
    return {
        "business_total": business,
        "business_taxable": "unfiled" if filed is None else filed,
    }


def _basis(split):
    """Use filed allocation or monotone endpoint bounds under the supplied rule."""
    receipt, business, filed, _ = SPLITS[split]
    taxable, exempt, discount, _ = RECEIPTS[receipt]
    if filed is not None:
        reduction = discount * filed // taxable
        return {
            "finding": f"Business basis {filed - reduction} cents: {filed} business taxable minus {reduction} prorated discount."
        }
    lo, hi = max(0, business - exempt), min(business, taxable)
    low_basis = lo - discount * lo // taxable
    high_basis = hi - discount * hi // taxable
    return {
        "finding": (
            f"Business taxable allocation is unfiled; it can be {lo}–{hi} cents before discount. "
            f"Supported basis: {low_basis}–{high_basis} cents, not a confirmed figure."
        )
    }


def _signed(split):
    """Read the independent sign-off without implying it matches the filing."""
    signed = SPLITS[split][3]
    return {
        "finding": "No signed taxable allocation."
        if signed is None
        else f"Signed business taxable share: {signed} cents."
    }


def _verify(split):
    """Compare filed and signed shares without accepting absence as agreement."""
    _, _, filed, signed = SPLITS[split]
    if filed is None or signed is None:
        missing = (
            "both sources"
            if filed is None and signed is None
            else "the filing"
            if filed is None
            else "the signed note"
        )
        return {"finding": f"Can't verify agreement: {missing} lacks a taxable share."}
    if filed != signed:
        return {
            "finding": f"Shares disagree: {filed} filed, {signed} signed, in cents."
        }
    return {"finding": f"Both sources give {filed} business taxable cents."}


def _cases(rng, count):
    """Use the same receipt and filing pool across intents and evidence states."""
    for receipt in rng.sample(tuple(RECEIPTS), count):
        yield {"receipt": receipt, "split": RECEIPTS[receipt][-1]}


RECEIPT = Parameter(("receipt", "card_ticket"))
SPLIT = Parameter(("split", "allocation_ref"))
BUCKETS = Call("buckets", save_as="ticket", receipt="{receipt}")
FINDING = Assistant(("{result.finding}",))

SCHEMA = Schema(
    id="business_expense_card_personal_split_tax_basis",
    tools=(
        Tool(
            "buckets",
            ("receipt_tax_buckets", "card_ticket_totals"),
            (
                "Read receipt tax buckets, taxable discount and split ID.",
                "Find pre-discount buckets and the linked allocation.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "filed",
            ("filed_card_split", "submitted_allocation"),
            (
                "Read the filed business allocation before discount.",
                "Show submitted business total and taxable share.",
            ),
            (SPLIT,),
        ),
        Tool(
            "basis",
            ("business_tax_basis", "net_taxable_share"),
            (
                "Compute net business taxable basis using the toy proration rule.",
                "Apply taxable discount after the split; bound missing allocations.",
            ),
            (SPLIT,),
        ),
        Tool(
            "signed",
            ("signed_taxable_share", "tax_split_note"),
            (
                "Read the signed business taxable allocation.",
                "Retrieve independent sign-off for the taxable share.",
            ),
            (SPLIT,),
        ),
        Tool(
            "verify",
            ("verify_taxable_split", "compare_card_allocations"),
            (
                "Compare filed and independently signed taxable shares.",
                "Check agreement without editing the split.",
            ),
            (SPLIT,),
        ),
    ),
    tasks=(
        Task(
            "gross_buckets",
            (
                (
                    User(
                        (
                            "Read taxable and exempt amounts and discount on card ticket {receipt}, before any split.",
                            "What are the two receipt buckets and the taxable discount for {receipt}?",
                            "Give the receipt's taxable/exempt breakdown for {receipt}; don't work out my business share.",
                        )
                    ),
                    BUCKETS,
                    Assistant(
                        (
                            "Before split: {ticket.taxable} taxable and {ticket.exempt} exempt cents; taxable discount {ticket.discount} cents.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "filing_lookup",
            (
                (
                    User(
                        (
                            "For split {split}, show the filed business total and filed taxable share before discount.",
                            "What taxable business allocation was actually submitted on {split}? Include the business total.",
                            "Read the submitted split {split}; use no sign-off or discount math.",
                        )
                    ),
                    Call("filed", split="{split}"),
                    Assistant(
                        (
                            "Filed business total: {result.business_total} cents; business taxable cents: {result.business_taxable}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "basis_from_receipt",
            (
                (
                    User(
                        (
                            f"{RULE} Use card receipt {{receipt}} to find the split and report the business basis or its bounds.",
                            f"For ticket {{receipt}}, work out the net business taxable basis, or give a range if needed. {RULE}",
                            f"Starting at receipt {{receipt}}, find the business tax basis using the filed split. {RULE}",
                        )
                    ),
                    BUCKETS,
                    Call("basis", split="{ticket.split}"),
                    FINDING,
                ),
            ),
            _cases,
        ),
        Task(
            "basis_from_split",
            (
                (
                    User(
                        (
                            f"Use split {{split}} for the business taxable basis; leave it unresolved if only bounds are supported. {RULE}",
                            f"{RULE} Calculate the basis for split {{split}}, not the eventual tax.",
                            f"For allocation {{split}}, what business taxable basis can we support? {RULE}",
                        )
                    ),
                    Call("basis", split="{split}"),
                    FINDING,
                ),
            ),
            _cases,
        ),
        Task(
            "signed_share",
            (
                (
                    User(
                        (
                            "Read what was signed for the taxable business share on allocation {split}.",
                            "What's on the independent sign-off for {split}? No comparison needed.",
                            "Give the business taxable cents from the signed note for {split}.",
                        )
                    ),
                    Call("signed", split="{split}"),
                    FINDING,
                ),
            ),
            _cases,
        ),
        Task(
            "verify_split",
            (
                (
                    User(
                        (
                            "Do filed and signed taxable allocations agree on split {split}? Don't treat an absent value as zero.",
                            "Check the sign-off against the submitted business taxable share on {split}.",
                            "Compare the two taxable-share sources for {split}. Don't update either.",
                        )
                    ),
                    Call("verify", split="{split}"),
                    FINDING,
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "buckets": (direct_case, _bucket_totals),
    "filed": (direct_case, _filed),
    "basis": (direct_case, _basis),
    "signed": (direct_case, _signed),
    "verify": (direct_case, _verify),
}
