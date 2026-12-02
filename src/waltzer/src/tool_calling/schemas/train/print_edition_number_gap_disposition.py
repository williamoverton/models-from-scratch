"""Resolve missing numbered entries from the register and separate exception records."""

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


OUTCOMES = (
    "unused",
    "readback_differs",
    "unaccounted",
    "spoiled",
    "proof",
    "occupied",
    "draft",
)
NOTES = {
    "unused": "Signed edition closure: omit this slot from the numbered run.",
    "readback_differs": "Signed edition closure: omit this slot from the numbered run.",
    "unaccounted": "No matching exception entry in the filed notes.",
    "spoiled": "Signed spoil log: this slot's numbered impression was rejected.",
    "proof": "Signed proof register: mark is a proof sequence number, not an edition slot.",
    "occupied": "Signed edition closure: omit this slot from the numbered run.",
    "draft": "Unsigned closure draft proposes skipping this slot.",
}


def _fixtures():
    rng = Random(62591)
    size = 192
    books = rng.sample(range(0x100000, 0x1000000), len(OUTCOMES) * size)
    slips = rng.sample(range(0x100000, 0x1000000), len(books))
    rows = {}
    pools = {key: [] for key in OUTCOMES}
    confirmations = {}
    for outcome in OUTCOMES:
        for _ in range(size):
            book = f"ED-{books.pop():06X}"
            receipt = f"{slips.pop():06X}"
            limit = rng.choice((25, 30, 40, 45, 50, 60, 75, 100))
            number = str(rng.randint(1, limit))
            entry = (
                rng.choice(("issued impression", "archived impression"))
                if outcome == "occupied"
                else "no entry"
            )
            prefix = rng.choice(("Registrar file", "Edition packet", "Exception index"))
            note = f"{prefix}: {NOTES[outcome]}"
            rows[book] = (number, limit, entry, note, receipt)
            if outcome in ("unused", "readback_differs"):
                confirmations[receipt] = (
                    "intended unused" if outcome == "unused" else "unaccounted"
                )
            pools[outcome].append(book)
    return rows, pools, confirmations


ROWS, POOLS, CONFIRMATIONS = _fixtures()


def _slot(edition, slot):
    number, _, entry, _, _ = ROWS[edition]
    return {"entry": entry if slot == number else "slot not indexed"}


def _exception(edition, slot):
    number, _, _, note, _ = ROWS[edition]
    return {"note": note if slot == number else "no matching note"}


def _range(edition):
    return {"last": ROWS[edition][1]}


def _record(edition, slot, disposition):
    number, _, entry, note, receipt = ROWS[edition]
    if (
        slot == number
        and disposition == "intended unused"
        and entry == "no entry"
        and note.endswith(NOTES["unused"])
    ):
        return {"receipt": receipt}
    return {"status": "not entered"}


def _readback(receipt):
    return {"indexed_as": CONFIRMATIONS.get(receipt, "not indexed")}


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for edition in rng.sample(pool, count):
        yield {"edition": edition, "slot": ROWS[edition][0]}


REGISTER = User(
    (
        "For {edition} #{slot}, settle what the apparent gap means. Post only an intended-unused closure, and check what the index shows if you post.",
        "Resolve number {slot} in {edition}. Enter a gap disposition only for a documented intentional omission; confirm the index afterward.",
        "Check the gap at {edition}, slot {slot}. Record and verify it only if the record supports an intentional skip.",
    )
)
SLOT = Call("slot", edition="{edition}", slot="{slot}", save_as="slot_row")
NOTE = Call("exception", edition="{edition}", slot="{slot}", save_as="evidence")
RECORD = Call(
    "record",
    edition="{edition}",
    slot="{slot}",
    disposition="intended unused",
    save_as="posting",
)
READBACK = Call("readback", receipt="{posting.receipt}", save_as="index")
REPLIES = {
    "unused": "{edition} #{slot} was intentionally unused; the index confirms it (receipt {posting.receipt}).",
    "readback_differs": "The closure supports intended unused. Receipt {posting.receipt} was issued, but the index shows {index.indexed_as}; the posting isn't verified.",
    "unaccounted": "#{slot} is unaccounted for: neither a numbered entry nor a matching exception is filed. No posting.",
    "spoiled": "#{slot} belongs to a spoiled impression, not an intentional omission. No posting.",
    "proof": "That number is from the proof sequence. It does not fill the edition gap or authorize closing it. No posting.",
    "occupied": "The omission note conflicts with a registered {slot_row.entry}. Do not close #{slot} as unused.",
    "draft": "#{slot} is missing, but an unsigned proposal doesn't establish that it was intentionally unused. No posting.",
}


def _review(outcome):
    tail = (RECORD, READBACK) if outcome in ("unused", "readback_differs") else ()
    return Task(
        outcome,
        ((REGISTER, SLOT, NOTE, *tail, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(name, prompts, call, reply):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), _cases)


EDITION = Parameter(("edition", "edition_ref"))
NUMBER = Parameter(("slot", "number"))
SCHEMA = Schema(
    "print_edition_number_gap_disposition",
    (
        Tool(
            "slot",
            ("read_numbered_slot", "look_up_edition_slot"),
            (
                "Read the numbered impression register.",
                "Find the current numbered slot entry.",
            ),
            (EDITION, NUMBER),
        ),
        Tool(
            "exception",
            ("read_gap_note", "find_number_exception"),
            (
                "Read the independent exception note.",
                "Find filed evidence for the apparent gap.",
            ),
            (EDITION, NUMBER),
        ),
        Tool(
            "range",
            ("read_number_span", "lookup_edition_extent"),
            (
                "Read the declared numbering range.",
                "Find the upper number for this edition.",
            ),
            (EDITION,),
        ),
        Tool(
            "record",
            ("post_gap_disposition", "enter_unused_status"),
            (
                "Post an authorized unused disposition.",
                "File an unused-slot closure; returns a receipt.",
            ),
            (EDITION, NUMBER, Parameter(("disposition", "closure_status"))),
        ),
        Tool(
            "readback",
            ("read_gap_index", "lookup_closure_posting"),
            (
                "Read the independent gap index by receipt.",
                "Check the indexed disposition for a posting receipt.",
            ),
            (Parameter(("receipt", "posting_ref")),),
        ),
    ),
    (
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "slot_only",
            (
                "Is #{slot} entered in the numbered register for {edition}?",
                "Read the slot row, not the exception file: {edition} #{slot}.",
                "What does the numbered impression ledger show for {edition}, {slot}?",
            ),
            SLOT,
            "The numbered register shows {slot_row.entry} for #{slot}.",
        ),
        _lookup(
            "note_only",
            (
                "Read only the filed gap note for {edition} #{slot}.",
                "What exception evidence is on file for {edition}, number {slot}?",
                "Quote the exception file for slot {slot} in {edition}; don't close it.",
            ),
            NOTE,
            "{evidence.note}",
        ),
        _lookup(
            "range_only",
            (
                "What is the declared last number in {edition}?",
                "How far does the numbered run for {edition} go?",
                "Read {edition}'s numbering span, not a specific impression.",
            ),
            Call("range", edition="{edition}"),
            "The declared run is numbered 1–{result.last}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "slot": (direct_case, _slot),
    "exception": (direct_case, _exception),
    "range": (direct_case, _range),
    "record": (direct_case, _record),
    "readback": (direct_case, _readback),
}
