"""Repair the printed footnote number or the anchor link, not the note body."""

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


def _fixtures():
    rng = Random(50137)
    pages = (
        "Methods",
        "Site survey",
        "Cost estimates",
        "Appendix",
        "Photo credits",
        "Sources",
    )
    # Keep every repair/proof branch large enough to sample distinct documents.
    cases = [
        (fault, matches)
        for fault in ("number", "anchor", "none")
        for matches in (True, False)
    ] * 256
    rng.shuffle(cases)
    numbers = rng.sample(range(1000, 9999), len(cases))
    for number, (fault, matches) in zip(numbers, cases, strict=True):
        expected = rng.randint(2, 20)
        passage, neighbor = rng.sample(pages, 2)
        note = f"N{rng.randint(100, 999)}"
        body = f"{rng.getrandbits(20):05x}"
        other_links = f"{rng.getrandbits(20):05x}"
        printed = expected + rng.choice((-1, 1)) if fault == "number" else expected
        actual = neighbor if fault == "anchor" else passage
        # The exported proof can come from an old numbering cache or a stale link map.
        proof_source = "fresh" if matches else rng.choice(("old numbers", "old links"))
        proof = {
            "number": expected if proof_source != "old numbers" else expected + 1,
            "passage": passage if proof_source != "old links" else neighbor,
            "note": note,
            "body": body,
            "other_links": other_links,
        }
        current_proof = {
            **proof,
            "number": printed if proof_source != "old numbers" else proof["number"],
            "passage": actual if proof_source != "old links" else proof["passage"],
        }
        yield (
            f"D{number}",
            {
                "note": note,
                "passage": passage,
                "actual": actual,
                "body": body,
                "other_links": other_links,
                "printed": printed,
                "expected": expected,
                "fault": fault,
                "proof": proof,
                "current_proof": current_proof,
            },
        )


DOCUMENTS = dict(_fixtures())
PROOFS = {f"P{i}": row["proof"] for i, row in enumerate(DOCUMENTS.values(), 1)}
TICKETS = dict(zip(DOCUMENTS, PROOFS, strict=True))


def _anchor(document):
    row = DOCUMENTS[document]
    return {
        "note": row["note"],
        "linked": row["actual"],
        "intended": row["passage"],
        "other_links": row["other_links"],
    }


def _numbers(document):
    row = DOCUMENTS[document]
    return {"printed": row["printed"], "sequence": row["expected"]}


def _note(document):
    row = DOCUMENTS[document]
    return {"note": row["note"], "body": row["body"]}


def _repair(document, field, value):
    row = DOCUMENTS[document]
    allowed = {
        "number": ("number", str(row["expected"])),
        "passage": ("anchor", row["passage"]),
    }
    if allowed.get(field) != (row["fault"], value):
        return {"status": "not applied"}
    return {"proof": TICKETS[document]}


def _proof(source):
    if source in DOCUMENTS:
        return DOCUMENTS[source]["current_proof"]
    return PROOFS[source]


def _cases(rng, count, branch=None):
    pool = []
    for document, row in DOCUMENTS.items():
        proof = row["current_proof"] if row["fault"] == "none" else row["proof"]
        matches = (
            proof["number"] == row["expected"]
            and proof["passage"] == row["passage"]
            and all(proof[k] == row[k] for k in ("note", "body", "other_links"))
        )
        if branch is None or branch == (row["fault"], matches):
            pool.append(document)
    for document in rng.sample(pool, count):
        yield {"document": document}


DOC = Parameter(("document", "file"))
ANCHOR = Call("anchor", document="{document}", save_as="link")
NUMBERS = Call("numbers", document="{document}", save_as="order")
NOTE = Call("note", document="{document}", save_as="note_data")
REPAIR = User(
    (
        "Fix the footnote in {document}: correct its sequence label or restore its intended link as needed. Keep note text and other links. Check the exported proof even if no edit is needed.",
        "Repair the footnote in {document} if its number or passage link is wrong. Don't rewrite notes or disturb other links. Inspect the exported proof either way.",
        "In {document}, fix the footnote number or reconnect the note to its intended passage only if needed. Preserve content and other links, then verify the export.",
    )
)
VERIFY = Call("proof", source="{edit.proof}", save_as="proof_data")
VERIFY_CURRENT = Call("proof", source="{document}", save_as="proof_data")
RENUMBER = Call(
    "repair",
    document="{document}",
    field="number",
    value="{order.sequence}",
    save_as="edit",
)
REATTACH = Call(
    "repair",
    document="{document}",
    field="passage",
    value="{link.intended}",
    save_as="edit",
)
CONFIRMED = Assistant(
    (
        "Proof confirms footnote {proof_data.number} links to {proof_data.passage}, with the same note, text and other links.",
    )
)
DISPUTED = Assistant(
    (
        "The editor issued a proof ticket, but export shows {proof_data.number} at {proof_data.passage}; expected {order.sequence} at {link.intended}. I can't verify the repair.",
    )
)
BASELINE = (REPAIR, ANCHOR, NUMBERS, NOTE)

READ_LINK = User(
    (
        "Compare the current footnote attachment with the editorial target in {document}; no edits.",
        "In {document}, does the note link to its intended passage? Inspect only.",
        "Where does the footnote in {document} actually point, and where should it point?",
    )
)

READ_LABEL = User(
    (
        "Compare the printed footnote number with its place in {document}. Only inspect.",
        "What's the displayed versus sequence number in {document}?",
        "In {document}, check footnote numbering without making edits.",
    )
)
READ_BODY = User(
    (
        "Give me the note ID and text checksum for {document}.",
        "Fingerprint the footnote body in {document} without changing it.",
        "Which note is tracked in {document}, and what's its text checksum?",
    )
)

REPAIR_TASKS = tuple(
    Task(
        f"{fault}-{state}",
        ((*BASELINE, action, VERIFY, reply),),
        partial(_cases, branch=(fault, matches)),
    )
    for fault, action in (("number", RENUMBER), ("anchor", REATTACH))
    for state, matches, reply in (
        ("confirmed", True, CONFIRMED),
        ("unconfirmed", False, DISPUTED),
    )
)

SCHEMA = Schema(
    "document_footnote_anchor_reflow",
    (
        Tool(
            "anchor",
            ("read_anchor", "trace_note_link"),
            (
                "Compare linked and intended passages, with a seal for other links.",
                "Read the footnote attachment and editorial target.",
            ),
            (DOC,),
        ),
        Tool(
            "numbers",
            ("read_note_number", "inspect_footnote_order"),
            (
                "Compare printed label with order in the current flow.",
                "Read displayed and sequence footnote numbers.",
            ),
            (DOC,),
        ),
        Tool(
            "note",
            ("read_note_body", "fingerprint_note"),
            (
                "Read stable note ID and text checksum.",
                "Identify the note and fingerprint its contents.",
            ),
            (DOC,),
        ),
        Tool(
            "repair",
            ("correct_footnote", "patch_note_reference"),
            (
                "Fix the tracked footnote: field number gets a label; field passage gets a link target.",
                "Set the tracked note's number or passage. Returns an export proof ticket.",
            ),
            (
                DOC,
                Parameter(("field", "property")),
                Parameter(("value", "replacement")),
            ),
        ),
        Tool(
            "proof",
            ("read_note_proof", "inspect_exported_footnote"),
            (
                "Inspect the current export by document ID or the post-edit export by proof ticket.",
                "Read the rendered note, link and preservation seals from a document's current export or an edit ticket.",
            ),
            (Parameter(("source", "proof_ref")),),
        ),
    ),
    (
        *REPAIR_TASKS,
        Task(
            "already-correct",
            (
                (
                    *BASELINE,
                    VERIFY_CURRENT,
                    Assistant(
                        (
                            "The exported proof confirms footnote {proof_data.number} links to {proof_data.passage}, with the same note, text and other links. Nothing changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("none", True)),
        ),
        Task(
            "already-correct-export-mismatch",
            (
                (
                    *BASELINE,
                    VERIFY_CURRENT,
                    Assistant(
                        (
                            "The editor shows the right number and link, so I made no edit. The export shows {proof_data.number} at {proof_data.passage}; expected {order.sequence} at {link.intended}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("none", False)),
        ),
        Task(
            "anchor-audit",
            (
                (
                    READ_LINK,
                    ANCHOR,
                    Assistant(
                        (
                            "Note {link.note} links to {link.linked}; the intended passage is {link.intended}. Nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "display-audit",
            (
                (
                    READ_LABEL,
                    NUMBERS,
                    Assistant(
                        (
                            "Printed label: {order.printed}; sequence number: {order.sequence}. No edits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "note-fingerprint",
            (
                (
                    READ_BODY,
                    NOTE,
                    Assistant(
                        ("Note {note_data.note} has text checksum {note_data.body}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "anchor": (direct_case, _anchor),
    "numbers": (direct_case, _numbers),
    "note": (direct_case, _note),
    "repair": (direct_case, _repair),
    "proof": (direct_case, _proof),
}
