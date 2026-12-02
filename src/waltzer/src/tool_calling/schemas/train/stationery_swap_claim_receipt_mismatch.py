"""Partition depleted stationery stock against independent signed and claimed quantities."""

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


def _records():
    rng = Random(9526)
    refs = iter(rng.sample(range(10000, 99999), 3600))
    for i in range(1200):
        claim, receipt, ledger = (str(next(refs)) for _ in range(3))
        item = rng.choice(("erasers", "labels", "markers", "notecards"))
        signed = rng.randint(5, 20)
        if i % 5 == 0:
            claimed = depleted = signed
        elif i % 5 == 1:
            claimed = signed + rng.randint(1, 5)
            depleted = claimed + rng.randint(1, 4)
        elif i % 5 == 2:
            depleted = signed + rng.randint(1, 5)
            claimed = depleted + rng.randint(1, 4)
        elif i % 5 == 3:
            claimed = signed - rng.randint(1, 4)
            depleted = signed + rng.randint(1, 6)
        else:
            depleted = signed - rng.randint(1, 4)
            claimed = signed
        before = depleted + rng.randint(2, 20)
        yield claim, (receipt, ledger, item, claimed, signed, before, before - depleted)


_CLAIMS = dict(_records())
_RECEIPTS = {row[0]: (claim, row[4]) for claim, row in _CLAIMS.items()}
_LEDGERS = {row[1]: (claim, row[5], row[6]) for claim, row in _CLAIMS.items()}


def _claim(claim):
    receipt, ledger, item, claimed, *_ = _CLAIMS[claim]
    return {"item": item, "claimed": claimed, "receipt": receipt, "ledger": ledger}


def _receipt(receipt):
    claim, signed = _RECEIPTS[receipt]
    return {"claim": claim, "signed": signed}


def _ledger(ledger):
    claim, before, after = _LEDGERS[ledger]
    return {
        "claim": claim,
        "before": before,
        "after": after,
        "depleted": before - after,
    }


def _partition(claim, receipt, ledger):
    claimed = _CLAIMS[claim][3]
    receipt_claim, signed = _RECEIPTS[receipt]
    ledger_claim, before, after = _LEDGERS[ledger]
    if claim != receipt_claim or claim != ledger_claim:
        return {"status": "different pickups"}
    depleted = before - after
    documented = min(signed, depleted)
    disputed = min(max(claimed - signed, 0), depleted - documented)
    return {
        "documented": documented,
        "disputed": disputed,
        "unaccounted": depleted - documented - disputed,
        "status": "agree" if claimed == signed == depleted else "mismatch",
    }


def _flag(claim):
    receipt, ledger, *_ = _CLAIMS[claim]
    status = _partition(claim, receipt, ledger)["status"]
    return {"status": "flagged" if status == "mismatch" else "not flagged"}


def _cases(rng, count, *, agrees=None):
    eligible = [
        (claim, row)
        for claim, row in _CLAIMS.items()
        if agrees is None or (row[3] == row[4] == row[5] - row[6]) == agrees
    ]
    for claim, row in rng.sample(eligible, count):
        yield {"claim": claim, "receipt": row[0], "ledger": row[1]}


CLAIM = Call("claim", claim="{claim}", save_as="statement")
RECEIPT = Call("receipt", receipt="{statement.receipt}", save_as="signed")
LEDGER = Call("ledger", ledger="{statement.ledger}", save_as="stock")
PARTITION = Call(
    "partition",
    claim="{claim}",
    receipt="{statement.receipt}",
    ledger="{statement.ledger}",
    save_as="split",
)
REVIEW = User(
    (
        "For claim {claim}, compare the participant, signed slip and stock drop. Split the depletion, and flag the claim if any two of those quantities disagree.",
        "Audit pickup claim {claim}. Show documented, disputed and unaccounted depletion; open a discrepancy flag only on a mismatch.",
        "You may flag {claim} if the claim, receipt and ledger don't all agree. In either case, report the three parts of depleted stock.",
    )
)
TOTALS = (
    "Claimed {statement.claimed}, signed {signed.signed}, ledger drop {stock.depleted}. "
    "Depletion: {split.documented} documented, {split.disputed} disputed, {split.unaccounted} unaccounted."
)

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("claim", _claim),
        ("receipt", _receipt),
        ("ledger", _ledger),
        ("partition", _partition),
        ("flag", _flag),
    )
}

SCHEMA = Schema(
    "stationery_swap_claim_receipt_mismatch",
    (
        Tool(
            "claim",
            ("pickup_claim", "participant_report"),
            (
                "Read the claimed amount and evidence references.",
                "Fetch the participant's recorded unit claim.",
            ),
            (Parameter(("claim", "claim_ref")),),
        ),
        Tool(
            "receipt",
            ("signed_receipt", "read_pickup_slip"),
            (
                "Read signed outgoing units independently of the claim.",
                "Fetch the signed quantity for a pickup receipt.",
            ),
            (Parameter(("receipt", "slip_id")),),
        ),
        Tool(
            "ledger",
            ("stock_ledger", "ledger_delta"),
            (
                "Read before and after ledger stock.",
                "Get recorded depletion from a pickup ledger.",
            ),
            (Parameter(("ledger", "ledger_ref")),),
        ),
        Tool(
            "partition",
            ("partition_depletion", "split_stock_gap"),
            (
                "Split ledger depletion into signed, claim-only and unexplained units.",
                "Allocate the observed stock drop to documented, disputed and unaccounted quantities.",
            ),
            (
                Parameter(("claim", "claim_ref")),
                Parameter(("receipt", "slip_id")),
                Parameter(("ledger", "ledger_ref")),
            ),
        ),
        Tool(
            "flag",
            ("flag_mismatch", "record_discrepancy"),
            (
                "Flag a checked claim when record quantities differ.",
                "Record a discrepancy flag on a conflicting pickup.",
            ),
            (Parameter(("claim", "claim_ref")),),
        ),
    ),
    (
        Task(
            "review-flag",
            (
                (
                    REVIEW,
                    CLAIM,
                    RECEIPT,
                    LEDGER,
                    PARTITION,
                    Call("flag", claim="{claim}"),
                    Assistant((TOTALS + " Claim {result.status}.",)),
                ),
            ),
            partial(_cases, agrees=False),
        ),
        Task(
            "review-clear",
            (
                (
                    REVIEW,
                    CLAIM,
                    RECEIPT,
                    LEDGER,
                    PARTITION,
                    Assistant((TOTALS + " No flag needed.",)),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "split-only",
            (
                (
                    User(
                        (
                            "Partition the stock drop for claim {claim} using its signed receipt and ledger. Do not flag anything.",
                            "For claim {claim}, how many missing units are documented, disputed and unexplained? Read-only please.",
                            "Compare all three sources for {claim} and explain the depletion, but leave the claim unchanged.",
                        )
                    ),
                    CLAIM,
                    RECEIPT,
                    LEDGER,
                    PARTITION,
                    Assistant((TOTALS,)),
                ),
            ),
            _cases,
        ),
        Task(
            "claim-only",
            (
                (
                    User(
                        (
                            "What did the participant say they took under claim {claim}? Don't infer it from the receipt.",
                            "Read the submitted quantity for claim {claim}, not the stock figures.",
                            "Check the participant's own report for {claim}; I only need their stated item and amount.",
                        )
                    ),
                    CLAIM,
                    Assistant(
                        (
                            "The participant reported {statement.claimed} {statement.item}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt-only",
            (
                (
                    User(
                        (
                            "How many units were actually signed for on receipt {receipt}? Report the signed amount only.",
                            "Read the signature-backed quantity on {receipt} without changing records.",
                            "Check the stamped pickup slip {receipt}; what outgoing count does it document?",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "The receipt documents {result.signed} signed outgoing units.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "ledger-only",
            (
                (
                    User(
                        (
                            "Read stock ledger {ledger}. What was on hand before and after, and how many units dropped?",
                            "Get the inventory decrease for ledger {ledger} from the book counts, not the claim.",
                            "Check {ledger} for stock movement only; don't open any discrepancy flag.",
                        )
                    ),
                    Call("ledger", ledger="{ledger}"),
                    Assistant(
                        (
                            "Stock went from {result.before} to {result.after}, a drop of {result.depleted} units.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
