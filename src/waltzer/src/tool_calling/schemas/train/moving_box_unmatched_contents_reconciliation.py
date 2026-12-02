"""Reconcile two recorded lines while preserving identity and quantity uncertainty."""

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

ITEMS = (
    "felt pads",
    "candles",
    "saucers",
    "blocks",
    "washcloths",
    "paper clips",
    "spools",
    "tiles",
)


def _fixtures():
    rng = Random(7393)
    modes = [
        mode
        for mode in (
            "match",
            "ambiguous",
            "witness",
            "packed_range",
            "found_range",
            "wrong_line",
            "unequal",
            "readback",
        )
        for _ in range(320)
    ]
    rng.shuffle(modes)
    keys = rng.sample(range(1000, 9999), len(modes))
    lines = iter(rng.sample(range(10000, 99999), 3 * len(modes)))
    receipts = rng.sample(range(0x100000, 0xFFFFFF), len(modes))
    cases, candidates, quantities, witnesses, readbacks = {}, {}, {}, {}, {}
    for mode, number, token in zip(modes, keys, receipts, strict=True):
        ref = f"U{number}"
        packed, found, other = (f"L{next(lines)}" for _ in range(3))
        receipt = f"{token:06x}"
        cases[ref] = (mode, rng.choice(ITEMS), receipt)
        possible = [found, other] if mode == "ambiguous" else [found]
        rng.shuffle(possible)
        candidates[ref] = {"packed": packed, "found": possible}
        count = rng.randint(3, 34)
        left = str(count)
        right = (
            str(count + rng.choice((-2, -1, 1, 2))) if mode == "unequal" else str(count)
        )
        if mode == "packed_range":
            left = f"{count}–{count + rng.randint(1, 5)}"
            if rng.choice((True, False)):
                right = f"{count - 1}–{count + rng.randint(1, 4)}"
        elif mode == "found_range":
            right = f"{count}–{count + rng.randint(1, 5)}"
        quantities[ref] = {
            "packed": left,
            "found": right,
            "found_line": other if mode == "wrong_line" else found,
        }
        witnesses[ref] = {
            "packed": packed,
            "found": other if mode == "witness" else found,
        }
        # Receipt lookup represents the separately observed stored link, not an echo of a call.
        readbacks[receipt] = {
            "packed": packed,
            "found": found,
            "qty": str(count + rng.randint(1, 4)) if mode == "readback" else str(count),
        }
    return cases, candidates, quantities, witnesses, readbacks


CASES, CANDIDATES, QUANTITIES, WITNESSES, READBACKS = _fixtures()


def _candidates(ref):
    return CANDIDATES[ref]


def _quantities(ref):
    return QUANTITIES[ref]


def _witness(ref):
    return WITNESSES[ref]


def _record(ref, packed, found, qty):
    index, tallies, witness = CANDIDATES[ref], QUANTITIES[ref], WITNESSES[ref]
    if (
        index != {"packed": packed, "found": [found]}
        or witness != {"packed": packed, "found": found}
        or tallies["found_line"] != found
        or tallies["packed"] != qty
        or tallies["found"] != qty
        or not qty.isdecimal()
    ):
        return {"error": "identity or counts not established"}
    return {"receipt": CASES[ref][2]}


def _readback(receipt):
    return READBACKS[receipt]


def _cases(rng, count, modes=()):
    pool = [ref for ref, row in CASES.items() if not modes or row[0] in modes]
    for ref in rng.sample(pool, count):
        kind, item, _ = CASES[ref]
        rows = CANDIDATES[ref]
        yield {
            "ref": ref,
            "item": item,
            "options": " or ".join(rows["found"]),
            "ranged_side": "packed" if kind == "packed_range" else "found",
        }


REF = Parameter(("ref", "case_key"))
INDEX = Call("candidates", ref="{ref}", save_as="index")
QUANTITIES_CALL = Call("quantities", ref="{ref}", save_as="counts")
WITNESS = Call("witness", ref="{ref}", save_as="sheet")
RECORD_AND_VERIFY = (
    Call(
        "record",
        ref="{ref}",
        packed="{index.packed}",
        found="{counts.found_line}",
        qty="{counts.packed}",
        save_as="filing",
    ),
    Call("readback", receipt="{filing.receipt}", save_as="stored"),
)
RECONCILE = User(
    (
        "Reconcile {item} in {ref}. Keep both counts. Check the witness for a unique pair; file only if it agrees and that pair's exact counts match. Verify by receipt.",
        "For {ref} ({item}), report packed and found separately. If there's one pair, compare the witness. File only an agreed link with equal exact counts for those lines, then read it back.",
        "Keep the two {item} quantities in {ref} separate. Check a unique pairing against the witness; file only if confirmed with identical exact counts for both lines. Verify any receipt.",
    )
)

SCHEMA = Schema(
    "moving_box_unmatched_contents_reconciliation",
    (
        Tool(
            "candidates",
            ("candidate_content_lines", "inspect_match_index"),
            (
                "Read packed line and candidate found lines.",
                "List potential partners in the contents index.",
            ),
            (REF,),
        ),
        Tool(
            "quantities",
            ("unmatched_line_quantities", "read_side_counts"),
            (
                "Read the packed and counted-found quantities separately.",
                "Get both raw counts and the found line they refer to.",
            ),
            (REF,),
        ),
        Tool(
            "witness",
            ("content_link_witness", "read_separate_pairing"),
            (
                "Read a link from the independent witness sheet.",
                "Get the witness's packed and found line IDs.",
            ),
            (REF,),
        ),
        Tool(
            "record",
            ("file_content_link", "record_exact_reconciliation"),
            (
                "File a local packed/found link and exact quantity; return a receipt.",
                "Record confirmed line IDs with a shared exact count.",
            ),
            (
                REF,
                Parameter(("packed", "left_line")),
                Parameter(("found", "right_line")),
                Parameter(("qty", "exact_count")),
            ),
        ),
        Tool(
            "readback",
            ("content_link_readback", "receipt_stored_entry"),
            (
                "Read the stored line IDs and quantity by receipt.",
                "Retrieve the recorded link from the receipt key.",
            ),
            (Parameter(("receipt", "filing_token")),),
        ),
    ),
    (
        Task(
            "inspect_candidates",
            (
                (
                    User(
                        (
                            "List proposed contents links for {ref}; don't file anything.",
                            "Which found lines could match the packed line in {ref}?",
                            "Give me the match index for {ref}, not the witness.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        ("Packed {index.packed}; candidate found lines: {options}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_quantities",
            (
                (
                    User(
                        (
                            "What are the two independent quantities in {ref}?",
                            "Read the packed and found counts for {ref} without matching them.",
                            "Preserve any intervals in the separate quantities for {ref}.",
                        )
                    ),
                    QUANTITIES_CALL,
                    Assistant(
                        (
                            "Packed: {counts.packed}; found line {counts.found_line}: {counts.found}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_witness",
            (
                (
                    User(
                        (
                            "Read the independent link witness for {ref}.",
                            "What are the line IDs on the witness sheet for {ref}?",
                            "For {ref}, show just the witness pairing, not the candidate index.",
                        )
                    ),
                    WITNESS,
                    Assistant(("The witness links {sheet.packed} to {sheet.found}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_supported_link",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    WITNESS,
                    *RECORD_AND_VERIFY,
                    Assistant(
                        (
                            "Packed {counts.packed}; found {counts.found}. Receipt {filing.receipt} confirms {stored.packed} → {stored.found} with {stored.qty} recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("match",)),
        ),
        Task(
            "hold_ambiguous_identity",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    Assistant(
                        (
                            "Packed {counts.packed}; found count for {counts.found_line}: {counts.found}. Found candidates are {options}; no link filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("ambiguous",)),
        ),
        Task(
            "hold_witness_disagreement",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    WITNESS,
                    Assistant(
                        (
                            "Packed {counts.packed}; found {counts.found} on {counts.found_line}. The witness instead links to {sheet.found}, so I did not file a link.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("witness",)),
        ),
        Task(
            "hold_intervals",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    WITNESS,
                    Assistant(
                        (
                            "Packed {counts.packed}; found {counts.found}. The {ranged_side} count isn't exact. I kept the recorded quantities separate and filed no link.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("packed_range", "found_range")),
        ),
        Task(
            "hold_wrong_count_line",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    WITNESS,
                    Assistant(
                        (
                            "Packed {counts.packed}; found {counts.found} on {counts.found_line}. Both identity records name {sheet.found}, which has no count here. No link filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("wrong_line",)),
        ),
        Task(
            "hold_quantity_mismatch",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    WITNESS,
                    Assistant(
                        (
                            "Packed {counts.packed}; found {counts.found}. The witness agrees on the IDs, but the exact counts differ; no link filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("unequal",)),
        ),
        Task(
            "flag_readback_mismatch",
            (
                (
                    RECONCILE,
                    INDEX,
                    QUANTITIES_CALL,
                    WITNESS,
                    *RECORD_AND_VERIFY,
                    Assistant(
                        (
                            "Packed {counts.packed}; found {counts.found}. Receipt {filing.receipt} reads back {stored.qty}, not {counts.packed}; the filing is not verified. I made no further edits.",
                        )
                    ),
                ),
            ),
            partial(_cases, modes=("readback",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "candidates": (direct_case, _candidates),
    "quantities": (direct_case, _quantities),
    "witness": (direct_case, _witness),
    "record": (direct_case, _record),
    "readback": (direct_case, _readback),
}
