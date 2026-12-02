"""Trace tempo acceptance and supersession without editing the set list."""

import random
from functools import partial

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

_PERFORMERS = (
    "Mira Sato",
    "Noel Finch",
    "Robin Leung",
    "Bea Moss",
    "Inez Bell",
    "Hal Pike",
)


def _records():
    rng = random.Random(68873)
    refs = iter(rng.sample(range(10000, 99000), 8250))
    notes = [f"N{next(refs)}" for _ in range(1500)]
    books = [f"B{next(refs)}" for _ in range(750)]
    for index in range(1500):
        note = notes[index]
        past, current, receipt, old_receipt = (f"{p}{next(refs)}" for p in "RRAA")
        performer, other_performer = rng.sample(_PERFORMERS, 2)
        original, proposed, different = rng.sample(range(66, 141, 2), 3)
        branch = index % 5
        if branch == 0:
            proposed = original
        wrong_note = branch == 3 and index % 3 == 0
        wrong_rev = branch == 3 and index % 3 == 1
        wrong_performer = branch == 3 and index % 3 == 2
        yield {
            "note": note,
            "book": books[index // 2],
            "performer": performer,
            "original": original,
            "past": past,
            "current": current,
            "proposed": proposed,
            "receipt": receipt,
            "old_receipt": old_receipt,
            "approval": {
                "note": notes[index ^ 1] if wrong_note else note,
                "revision": past if wrong_rev else current,
                "performer": other_performer if wrong_performer else performer,
                "bpm": different
                if branch == 4
                else original
                if wrong_rev
                else proposed,
                "decision": "unsigned" if branch == 2 else "approved",
            },
        }


_NOTES = {row["note"]: row for row in _records()}
_BOOKS = {}
for row in _NOTES.values():
    _BOOKS.setdefault(row["book"], []).append(row["note"])
_REVISIONS = {
    row[key]: {"bpm": row[bpm], "receipt": row[ref]}
    for row in _NOTES.values()
    for key, bpm, ref in (
        ("past", "original", "old_receipt"),
        ("current", "proposed", "receipt"),
    )
}
_APPROVALS = {row["receipt"]: row["approval"] for row in _NOTES.values()}
_APPROVALS.update(
    {
        row["old_receipt"]: {
            "note": row["note"],
            "revision": row["past"],
            "performer": row["performer"],
            "bpm": row["original"],
            "decision": "approved",
        }
        for row in _NOTES.values()
    }
)


def _note(note):
    row = _NOTES[note]
    return {key: row[key] for key in ("performer", "original", "current")}


def _revision(revision):
    return _REVISIONS[revision]


def _approval(receipt):
    return _APPROVALS[receipt]


def _trail(note):
    row = _NOTES[note]
    return {"earlier": row["past"], "current": row["current"]}


def _index(book):
    return {"notes": ", ".join(_BOOKS[book])}


def _verdict(row):
    approval = row["approval"]
    if (approval["note"], approval["revision"], approval["performer"]) != (
        row["note"],
        row["current"],
        row["performer"],
    ):
        return "wrong_scope"
    if approval["decision"] != "approved":
        return "pending"
    if approval["bpm"] != row["proposed"]:
        return "conflict"
    return "accepted" if row["original"] == row["proposed"] else "superseded"


def _cases(rng, count, *, verdict=None):
    return rng.sample(
        [row for row in _NOTES.values() if verdict is None or _verdict(row) == verdict],
        count,
    )


NOTE = Parameter(("note", "tempo_note"))
REVISION = Parameter(("revision", "rev_id"))
RECEIPT = Parameter(("receipt", "signoff_ref"))
BOOK = Parameter(("book", "set_book"))
NOTE_READ = Call("note", note="{note}", save_as="header")
REVIEW = User(
    (
        "Is the tempo on {note} accepted as written or superseded? Check the current revision against performer signoff. Don't edit.",
        "Audit {note}: what tempo is backed by exact approval for the latest revision? Read only.",
        "Trace the approval status of {note}. Confirm the signoff matches the performer, revision and tempo before calling the note accepted or replaced.",
    )
)
_SUMMARIES = {
    "accepted": "{header.performer} approved {header.current} at the same {rev.bpm} BPM. The tempo is accepted unchanged.",
    "superseded": "{header.performer} approved {header.current} at {rev.bpm} BPM, superseding {header.original} BPM.",
    "pending": "{header.current} proposes {rev.bpm} BPM but is unsigned. The prior {header.original} BPM has not been superseded.",
    "wrong_scope": "Expected {note} / {header.current} / {header.performer}; the receipt names {signed.note} / {signed.revision} / {signed.performer}. No approval for the current tempo is established.",
    "conflict": "{header.current} lists {rev.bpm} BPM, but the matching receipt approves {signed.bpm} BPM. Do not treat the revision's tempo as accepted.",
}


def _review(verdict):
    return Task(
        verdict,
        (
            (
                REVIEW,
                NOTE_READ,
                Call("revision", revision="{header.current}", save_as="rev"),
                Call("approval", receipt="{rev.receipt}", save_as="signed"),
                Assistant((_SUMMARIES[verdict],)),
            ),
        ),
        partial(_cases, verdict=verdict),
    )


SIMULATIONS = {
    "note": (direct_case, _note),
    "revision": (direct_case, _revision),
    "approval": (direct_case, _approval),
    "trail": (direct_case, _trail),
    "index": (direct_case, _index),
}
SCHEMA = Schema(
    id="acoustic_setlist_annotation_revision_acceptance",
    tools=(
        Tool(
            "note",
            ("tempo_note_header", "read_tempo_note"),
            (
                "Read prior accepted BPM, performer and current ref.",
                "Get a note's approval baseline and revision pointer.",
            ),
            (NOTE,),
        ),
        Tool(
            "revision",
            ("read_tempo_revision", "revision_value"),
            (
                "Read proposed BPM and its receipt ref.",
                "Get the tempo filed in one revision.",
            ),
            (REVISION,),
        ),
        Tool(
            "approval",
            ("performer_receipt", "read_signoff"),
            (
                "Read the independent performer approval record.",
                "Look up signed scope, tempo and decision.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "trail",
            ("revision_order", "note_history"),
            (
                "List revision refs in order; not approvals.",
                "Get earlier and current revision IDs.",
            ),
            (NOTE,),
        ),
        Tool(
            "index",
            ("book_tempo_index", "find_tempo_notes"),
            (
                "List tempo note IDs in a set book.",
                "Find candidate annotation refs by book.",
            ),
            (BOOK,),
        ),
    ),
    tasks=(
        *(_review(verdict) for verdict in _SUMMARIES),
        Task(
            "baseline",
            (
                (
                    User(
                        (
                            "What was the previously accepted tempo on {note}, not the latest proposal?",
                            "Read the baseline BPM for {note}; no need to rule on the current edit.",
                            "Give me the last accepted baseline recorded on {note}.",
                        )
                    ),
                    NOTE_READ,
                    Assistant(
                        (
                            "{note} records a prior accepted baseline of {header.original} BPM.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_proposal",
            (
                (
                    User(
                        (
                            "What BPM is written in revision {current}? No approval check needed.",
                            "Give me the proposed tempo on {current}.",
                            "Read the tempo filed under {current}, not what the performer signed.",
                        )
                    ),
                    Call("revision", revision="{current}"),
                    Assistant(("{current} lists {result.bpm} BPM.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_receipt",
            (
                (
                    User(
                        (
                            "What exactly does receipt {receipt} say?",
                            "Read the performer decision, scope and tempo on {receipt} without judging the revision.",
                            "Transcribe the signoff data from {receipt} only.",
                        )
                    ),
                    Call("approval", receipt="{receipt}"),
                    Assistant(
                        (
                            "{result.performer}, {result.note} / {result.revision} at {result.bpm} BPM: {result.decision}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "revision_order",
            (
                (
                    User(
                        (
                            "What are the earlier and current revision IDs for {note}? No approval check.",
                            "Read revision order on {note} without evaluating the tempo.",
                            "Which revision came first for {note}, and which is current?",
                        )
                    ),
                    Call("trail", note="{note}"),
                    Assistant(
                        ("Earlier: {result.earlier}. Current: {result.current}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "choose_note",
            (
                (
                    User(
                        (
                            "Which tempo notes are in {book}? I haven't chosen one to audit.",
                            "Find the tempo note IDs for {book}; wait for me to pick before checking approval.",
                            "Before checking performer approval in {book}, list the available notes. Don't assume which one I mean.",
                        )
                    ),
                    Call("index", book="{book}"),
                    Assistant(
                        ("Tempo notes: {result.notes}. Which one should I check?",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
