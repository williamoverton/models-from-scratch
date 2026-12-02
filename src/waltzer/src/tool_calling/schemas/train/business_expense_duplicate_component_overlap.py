"""Reconcile duplicate components of fictional claims, not whole receipts."""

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
    """Create linked uploads, claim manifests, and independent allocation notes."""
    rng = Random(44917)
    cases, manifests = {}, {}
    refs = iter(rng.sample(range(10000, 99999), 1200))
    for _ in range(600):
        pair, manifest = (f"{next(refs)}" for _ in range(2))
        fee, shared = rng.randrange(460, 1920, 5), rng.randrange(4200, 8800, 10)
        a, b = rng.randrange(1400, 3550, 10), rng.randrange(900, 3200, 10)
        start = rng.randrange(0, shared - b + 1, 10)
        state = rng.choice(("located", "located", "unlocated", "missing"))
        note = rng.choice((start, (start + 10) % (shared - b + 1), None))
        manifests[manifest] = {
            "fee": fee,
            "shared": shared,
            "a": a,
            "b": b if state != "missing" else None,
            "start": start if state == "located" else None,
            "note": note,
            "note_length": b,
            "gross_a": fee + shared + rng.randrange(2000, 5300, 5),
            "gross_b": fee + shared + rng.randrange(2000, 5300, 5),
        }
        cases[pair] = manifest
    return cases, manifests


PAIRS, MANIFESTS = _fixtures()


def _span(start, length):
    """Render an interval of allocated cents without inventing missing endpoints."""
    if length is None:
        return "no amount or range filed"
    return (
        f"{length} cents, position unknown"
        if start is None
        else f"[{start}, {start + length})"
    )


def _receipts(pair):
    """Read the uploads' whole-receipt totals, in cents."""
    row = MANIFESTS[PAIRS[pair]]
    return {"A_cents": row["gross_a"], "B_cents": row["gross_b"]}


def _claims(pair):
    """Read what both submitted claims actually allocate."""
    manifest = PAIRS[pair]
    row = MANIFESTS[manifest]
    return {
        "manifest": manifest,
        "fee_each": row["fee"],
        "shared_line": row["shared"],
        "A_span": _span(0, row["a"]),
        "B_span": _span(row["start"], row["b"]),
    }


def _overlap(manifest):
    """Intersect located intervals; report a separate conditional range otherwise."""
    row = MANIFESTS[manifest]
    fee, a, b, start = row["fee"], row["a"], row["b"], row["start"]
    if start is not None:
        overlap = max(0, min(a, start + b) - start)
        return {"guaranteed": fee + overlap, "additional": "none; both ranges filed"}
    if b is None:
        return {"guaranteed": fee, "additional": f"0–{a} cents; B's amount is missing"}
    lo = max(0, a + b - row["shared"])
    return {
        "guaranteed": fee + lo,
        "additional": f"0–{min(a, b) - lo} cents; B's position is missing",
    }


def _note(manifest):
    """Read the signed allocation separately from the submitted manifest."""
    row = MANIFESTS[manifest]
    return {
        "signed_B": _span(
            row["note"], row["note_length"] if row["note"] is not None else None
        )
    }


def _verify(manifest):
    """Compare submitted B against the independently signed allocation note."""
    row = MANIFESTS[manifest]
    submitted = _span(row["start"], row["b"])
    signed = _note(manifest)["signed_B"]
    if row["note"] is None or row["start"] is None:
        finding = "inconclusive; don't confirm a match"
    elif submitted == signed:
        finding = "the ranges agree"
    else:
        finding = "the ranges disagree"
    return {"submitted": submitted, "signed": signed, "finding": finding}


def _cases(rng, count):
    """Sample the same portfolio of filing states for every request intent."""
    for pair in rng.sample(tuple(PAIRS), count):
        yield {"pair": pair, "manifest": PAIRS[pair]}


PAIR = Parameter(("pair", "upload_pair"))
MANIFEST = Parameter(("manifest", "claim_sheet"))
TOTALS = Call("receipts", pair="{pair}")
CLAIMS = Call("claims", save_as="filings", pair="{pair}")
OVERLAP_REPLY = Assistant(
    (
        "Guaranteed overlap: {result.guaranteed} cents. Possible additional overlap: {result.additional}.",
    )
)
VERIFY_REPLY = Assistant(
    (
        "Filed B: {result.submitted}; signed B: {result.signed}. Finding: {result.finding}.",
    )
)

SCHEMA = Schema(
    id="business_expense_duplicate_component_overlap",
    tools=(
        Tool(
            "receipts",
            ("receipt_totals", "upload_face_values"),
            (
                "Read both gross receipt totals.",
                "Return face amounts, not claimed allocations.",
            ),
            (PAIR,),
        ),
        Tool(
            "claims",
            ("claim_manifest", "filed_components"),
            (
                "Read filed component ranges and their manifest ID.",
                "Find the claim sheet and submitted splits.",
            ),
            (PAIR,),
        ),
        Tool(
            "overlap",
            ("component_overlap", "duplicate_cents"),
            (
                "Compute exact and conditional overlap on a claim sheet.",
                "Intersect allocated component ranges, not gross totals.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "note",
            ("signed_allocation", "allocation_note"),
            (
                "Read B's signed split alone.",
                "Retrieve the independent allocation note.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "verify",
            ("verify_allocation", "compare_signed_split"),
            (
                "Check filed B against its independent signed note.",
                "Compare submitted and signed ranges without changing either.",
            ),
            (MANIFEST,),
        ),
    ),
    tasks=(
        Task(
            "gross_totals",
            (
                (
                    User(
                        (
                            "What were the uploaded receipt totals for pair {pair}, not the duplicate amount?",
                            "Give the two gross amounts for uploads {pair}.",
                            "Read the face values for pair {pair}; leave the splits alone.",
                        )
                    ),
                    TOTALS,
                    Assistant(
                        ("A: {result.A_cents} cents; B: {result.B_cents} cents.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "submitted_scope",
            (
                (
                    User(
                        (
                            "For pair {pair}, show the submitted component allocations, not the signed note.",
                            "What fee and shared-line slices were filed in pair {pair}?",
                            "Read the claim sheet and tell me which cents each claim assigns on pair {pair}.",
                        )
                    ),
                    CLAIMS,
                    Assistant(
                        (
                            "Sheet {filings.manifest}: {filings.fee_each} cents of the same fee each. Shared line {filings.shared_line} cents; A {filings.A_span}, B {filings.B_span}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_pair",
            (
                (
                    User(
                        (
                            "Use the filed allocations for pair {pair}. How much is certainly duplicated, and how much more might be?",
                            "Find the sheet for pair {pair} and separate proven duplicate cents from possible overlap.",
                            "For pair {pair}, calculate exact and conditional component overlap, not gross receipt totals.",
                        )
                    ),
                    CLAIMS,
                    Call("overlap", manifest="{filings.manifest}"),
                    OVERLAP_REPLY,
                ),
            ),
            _cases,
        ),
        Task(
            "compute_on_sheet",
            (
                (
                    User(
                        (
                            "The claim sheet is {manifest}. Compute its confirmed overlap and any conditional range.",
                            "On manifest {manifest}, how many cents are exact duplicates and how many might be?",
                            "Give the component overlap breakdown for sheet {manifest}.",
                        )
                    ),
                    Call("overlap", manifest="{manifest}"),
                    OVERLAP_REPLY,
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_note",
            (
                (
                    User(
                        (
                            "Show the signed allocation note for manifest {manifest}, without comparing it.",
                            "What range is signed for claim B on sheet {manifest}?",
                            "Read B's independent sign-off for {manifest}; not the submitted split.",
                        )
                    ),
                    Call("note", manifest="{manifest}"),
                    Assistant(("Signed B: {result.signed_B}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_signoff",
            (
                (
                    User(
                        (
                            "Does the filed B split on manifest {manifest} match the signed note? Don't mark it confirmed if either is missing.",
                            "Compare the submitted B range with the independent sign-off on sheet {manifest}.",
                            "Check agreement on B for sheet {manifest}; no edits.",
                        )
                    ),
                    Call("verify", manifest="{manifest}"),
                    VERIFY_REPLY,
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "receipts": (direct_case, _receipts),
    "claims": (direct_case, _claims),
    "overlap": (direct_case, _overlap),
    "note": (direct_case, _note),
    "verify": (direct_case, _verify),
}
