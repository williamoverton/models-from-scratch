"""Reconcile intact sheets and recovered pieces without converting between them."""

from functools import partial
import random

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


def _batches():
    rng = random.Random(83312)
    for number in rng.sample(range(10000, 99999), 360):
        batch = f"B{number}"
        posting, first, other = (f"R{n}" for n in rng.sample(range(100, 999), 3))
        sheets, pieces = rng.randint(8, 40), rng.randint(0, 12)
        issued, returned = rng.randint(2, 7), rng.randint(1, 4)
        intact_back = rng.randint(0, issued)
        basis = rng.choice(("pieces", "cm2"))
        returns = ((first, returned, "pieces"),)
        if rng.choice((True, False)):
            returns += returns
        other_qty = rng.randint(1, 3)
        entries = (*returns, (other, other_qty, basis))
        expected_sheets = sheets - issued + intact_back
        expected_pieces = pieces + returned + (other_qty if basis == "pieces" else 0)
        drift = rng.choice(((0, 0), (0, 0), (0, 1), (-1, 0)))
        yield (
            batch,
            (
                posting,
                sheets,
                pieces,
                (issued, intact_back),
                entries,
                (expected_sheets + drift[0], expected_pieces + drift[1]),
            ),
        )


BATCHES = dict(_batches())


def _receipts(batch):
    posting, sheets, pieces, (issued, intact_back), entries, _ = BATCHES[batch]
    return {
        "replay_ref": posting,
        "opening": f"{sheets} sheets, {pieces} pieces",
        "sheet_flow": f"{issued} out, {intact_back} intact back",
        "remnants": "; ".join(f"{ref} {qty} {basis}" for ref, qty, basis in entries),
        "policy": "Credit each remnant ref once, in pieces only.",
    }


def _replay(batch, replay_ref):
    posting, sheets, pieces, (issued, intact_back), entries, _ = BATCHES[batch]
    if replay_ref != posting:
        return {"error": "Replay ref is not from this receipt batch."}
    seen = set()
    duplicates, held = [], []
    for ref, qty, basis in entries:
        if ref in seen:
            duplicates.append(ref)
        elif basis != "pieces":
            held.append(ref)
        else:
            pieces += qty
        seen.add(ref)
    return {
        "sheets": sheets - issued + intact_back,
        "pieces": pieces,
        "duplicate": ", ".join(duplicates) or "none",
        "basis_hold": ", ".join(held) or "none",
    }


def _count(batch):
    sheets, pieces = BATCHES[batch][-1]
    return {"sheets": sheets, "pieces": pieces}


def _policy(batch):
    return {
        "remnants": "one count per recovered piece",
        "whole_sheets": "issues and intact returns tracked separately",
        "missing": "a piece tally or approved conversion is required",
    }


def _trail(batch, return_ref):
    rows = [(qty, basis) for ref, qty, basis in BATCHES[batch][4] if ref == return_ref]
    return {
        "rows": len(rows),
        "basis": rows[0][1] if rows else "not found",
        "quantity": rows[0][0] if rows else 0,
    }


def _cases(rng, count, *, match=None):
    keys = list(BATCHES)
    if match is not None:
        keys = [batch for batch in keys if match == _agrees(batch)]
    for _ in range(count):
        batch = rng.choice(keys)
        yield {"batch": batch, "return_ref": rng.choice(BATCHES[batch][4])[0]}


def _agrees(batch):
    replay = _replay(batch, BATCHES[batch][0])
    return _count(batch) == {"sheets": replay["sheets"], "pieces": replay["pieces"]}


RECEIPTS = Call("receipts", batch="{batch}", save_as="slips")
REPLAY = Call(
    "replay", batch="{batch}", replay_ref="{slips.replay_ref}", save_as="balance"
)
COUNT = Call("count", batch="{batch}", save_as="counted")
SUMMARY = "Replay: {balance.sheets} sheets, {balance.pieces} pieces. Duplicate: {balance.duplicate}; basis hold: {balance.basis_hold}."
AUDIT = User(
    (
        "Audit {batch}: replay the receipts and compare both balances with the independent count.",
        "For {batch}, does the count agree with a receipt replay? Keep pieces separate from sheets.",
        "Reconcile {batch} from its slips, then report agreement or disagreement with the stock count.",
    )
)


def _audit(match):
    verdict = "Agrees" if match else "Disagrees"
    return Task(
        "count_agrees" if match else "count_differs",
        (
            (
                AUDIT,
                RECEIPTS,
                REPLAY,
                COUNT,
                Assistant(
                    (
                        f"{verdict} with the count of {{counted.sheets}} sheets and {{counted.pieces}} pieces. "
                        + SUMMARY,
                    )
                ),
            ),
        ),
        partial(_cases, match=match),
    )


BATCH = Parameter(("batch", "wrap_run"))
SCHEMA = Schema(
    id="gift_wrap_ledger_recovered_remnant_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "receipts",
            ("read_wrap_slips", "get_wrap_receipts"),
            ("Read openings and receipts.", "Get issue and return rows for replay."),
            (BATCH,),
        ),
        Tool(
            "replay",
            ("replay_wrap_balance", "reconcile_remnants"),
            (
                "Replay distinct piece returns and sheet issues.",
                "Compute balances from a receipt replay ref.",
            ),
            (BATCH, Parameter(("replay_ref", "receipt_key"))),
        ),
        Tool(
            "count",
            ("read_bin_count", "fetch_stock_count"),
            ("Read the separate stock count.", "Get observed sheets and pieces."),
            (BATCH,),
        ),
        Tool(
            "policy",
            ("read_return_basis", "get_remnant_rules"),
            ("Read accepted return units.", "Get the sheet and piece posting rules."),
            (BATCH,),
        ),
        Tool(
            "trail",
            ("find_return_rows", "inspect_remnant_ref"),
            (
                "Find rows carrying one return ref.",
                "Look up a return's receipt occurrences.",
            ),
            (BATCH, Parameter(("return_ref", "slip_ref"))),
        ),
    ),
    tasks=(
        _audit(True),
        _audit(False),
        Task(
            "expected_balance",
            (
                (
                    User(
                        (
                            "Work out the ledger balance for {batch} from slips only; list duplicate and held returns.",
                            "What should {batch} show from the receipt log before checking the bins?",
                            "Replay {batch} without a stock count and identify any returns not credited.",
                        )
                    ),
                    RECEIPTS,
                    REPLAY,
                    Assistant((SUMMARY,)),
                ),
            ),
            _cases,
        ),
        Task(
            "count_only",
            (
                (
                    User(
                        (
                            "Read the actual bin count for {batch}; don't replay the ledger.",
                            "For {batch}, I just need what was counted in stock.",
                            "How many sheets and remnants did the stock counter observe for {batch}?",
                        )
                    ),
                    COUNT,
                    Assistant(
                        (
                            "Counted: {counted.sheets} sheets and {counted.pieces} pieces.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "area_note",
            (
                (
                    User(
                        (
                            "Can I post an area-only remnant note to the piece column for {batch}? Check the rule first.",
                            "For {batch}, all I have is a remnant area. Is that enough to credit pieces?",
                            "Look up the posting basis for {batch}; I have no piece tally, only area.",
                        )
                    ),
                    Call("policy", batch="{batch}"),
                    Assistant(("Nothing posted: {result.missing}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "return_occurrences",
            (
                (
                    User(
                        (
                            "How often does return {return_ref} occur in {batch}? Inspect the slips, not the count.",
                            "Check receipt occurrences for {return_ref} in {batch} without changing balances.",
                            "Look up {return_ref} in {batch}; is it one receipt row or a repeated entry?",
                        )
                    ),
                    Call("trail", batch="{batch}", return_ref="{return_ref}"),
                    Assistant(
                        (
                            "{return_ref}: receipt rows {result.rows}; recorded quantity {result.quantity}, basis {result.basis}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "receipts": (direct_case, _receipts),
    "replay": (direct_case, _replay),
    "count": (direct_case, _count),
    "policy": (direct_case, _policy),
    "trail": (direct_case, _trail),
}
