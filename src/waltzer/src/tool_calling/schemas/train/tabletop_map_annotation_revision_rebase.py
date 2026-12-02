"""Rebase a tabletop annotation only when its exact feature and cell survive a revision."""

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


def _notebooks():
    rng = Random(87145)
    revisions = ("Ash", "Pear", "Plum", "Yew")
    features = ("Bee Inn", "Tin Mill", "Bell Pond", "Fern Hall")
    for number in rng.sample(range(1000, 9900), 850):
        old, target = rng.sample(revisions, 2)
        filed = rng.choice(
            (
                target,
                target,
                target,
                target,
                next(r for r in revisions if r not in (old, target)),
            )
        )
        name = rng.choice(features)
        x, y = rng.randrange(1, 8), rng.randrange(1, 8)
        mark = {
            "rev": old,
            "feature": name,
            "cell": f"{x},{y}",
            "anchor": f"{name}@{x},{y}",
        }
        start, insert = rng.randrange(1, 8), rng.randrange(1, 3)
        registered = x + (insert if x >= start else 0)
        dx, dy = rng.choice((-1, 0, 1)), rng.choice((0, 1, 2))
        landing_x, landing_y = registered + dx, y + dy
        primary = f"{landing_x},{landing_y}"
        kind = rng.choice(("one", "one", "one", "one", "split", "missing"))
        cells = {
            "one": (primary,),
            "split": (primary, f"{landing_x + 1},{landing_y}"),
            "missing": (),
        }[kind]
        shift = f"({dx},{dy}) or ({dx + 1},{dy})" if kind == "split" else f"({dx},{dy})"
        moves = f"insert {insert} at col {start}; {name} then moves {shift}"
        # The proof represents the final label placement, with its own printing and naming errors.
        observed = rng.choice(
            (primary, primary, primary, primary, f"{landing_x},{landing_y + 1}")
        )
        proof = {
            "rev": rng.choice((target, target, target, target, target, old)),
            "cell": observed,
            "feature": rng.choice((name, name, name, name, rng.choice(features))),
            "ref": f"P{rng.randrange(100, 999)}",
        }
        yield (
            f"N{number}",
            (mark, target, filed, moves, cells, f"L{rng.randrange(100, 999)}", proof),
        )


BOOKS = dict(_notebooks())


def _annotation(book):
    return BOOKS[book][0]


def _moves(book, source, target, anchor):
    mark, _, filed, moves, cells, ref, _ = BOOKS[book]
    if (source, target) != (mark["rev"], filed):
        return {"moves": "revision pair not filed", "cells": "none"}
    if anchor != mark["anchor"] or not cells:
        return {"moves": "exact source anchor not listed", "cells": "none"}
    return {"moves": moves, "cells": "; ".join(cells), "ref": ref}


def _placement(book):
    return BOOKS[book][6]


def _outcome(book):
    mark, target, filed, _, cells, _, proof = BOOKS[book]
    if target != filed:
        return "revision_unknown"
    if not cells:
        return "anchor_missing"
    if len(cells) > 1:
        return "split"
    if (proof["rev"], proof["feature"], proof["cell"]) != (
        target,
        mark["feature"],
        cells[0],
    ):
        return "proof_conflict"
    return "rebased"


def _rebase(book, revision, cell, ledger_ref, proof_ref):
    _, target, _, _, cells, ref, proof = BOOKS[book]
    if _outcome(book) != "rebased" or (revision, cell, ledger_ref, proof_ref) != (
        target,
        cells[0],
        ref,
        proof["ref"],
    ):
        return {"status": "not rebased"}
    return {"status": "rebased", "rev": revision, "cell": cell}


def _cases(rng, count, *, outcome=None):
    pool = [book for book in BOOKS if outcome is None or _outcome(book) == outcome]
    for _ in range(count):
        book = rng.choice(pool)
        mark, target, *_ = BOOKS[book]
        yield {
            "book": book,
            "target": target,
            "source": mark["rev"],
            "anchor": mark["anchor"],
        }


BOOK = Parameter(("book", "annotation_file"))
NOTE = Call("annotation", book="{book}", save_as="note")
MOVES = Call(
    "moves",
    book="{book}",
    source="{note.rev}",
    target="{target}",
    anchor="{note.anchor}",
    save_as="ledger",
)
PROOF = Call("placement", book="{book}", save_as="proof")
REBASE = User(
    (
        "Rebase the annotation in {book} to {target} only if its exact old anchor has one destination and the final proof agrees.",
        "Move {book}'s note to {target} if the revision ledger and layout proof agree on one cell for the same feature.",
        "Apply {book}'s annotation update for {target}, but only with a unique exact-anchor match confirmed by the layout proof.",
    )
)


def _rebase_task(outcome):
    trace = (REBASE, NOTE, MOVES)
    if outcome in ("proof_conflict", "rebased"):
        trace += (PROOF,)
    if outcome == "rebased":
        trace += (
            Call(
                "rebase",
                book="{book}",
                revision="{target}",
                cell="{ledger.cells}",
                ledger_ref="{ledger.ref}",
                proof_ref="{proof.ref}",
            ),
        )
    reply = {
        "revision_unknown": "No ledger for {note.rev} to {target}; the annotation stays put.",
        "anchor_missing": "The ledger doesn't list {note.anchor} for this revision pair. I left the note unchanged.",
        "split": "The ledger gives {ledger.cells} for {note.anchor}. Neither cell was selected.",
        "proof_conflict": "The ledger gives {note.feature} at {ledger.cells} in {target}; proof shows {proof.feature} at {proof.cell} in {proof.rev}. No update.",
        "rebased": "{note.feature}: {result.status} to {result.cell} in {result.rev}.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="tabletop_map_annotation_revision_rebase",
    offer_all_tools=True,
    tools=(
        Tool(
            "annotation",
            ("read_map_annotation", "get_note_anchor"),
            (
                "Read a note's exact feature, cell and revision.",
                "Get the original note and its feature@cell anchor.",
            ),
            (BOOK,),
        ),
        Tool(
            "moves",
            ("read_revision_ledger", "find_anchor_moves"),
            (
                "Get insertion shifts and candidate cells for an exact old anchor.",
                "Find ledger matches between two revisions by feature@cell.",
            ),
            (
                BOOK,
                Parameter(("source", "from_rev")),
                Parameter(("target", "to_rev")),
                Parameter(("anchor", "feature_at_cell")),
            ),
        ),
        Tool(
            "placement",
            ("read_final_map_proof", "get_proof_placement"),
            (
                "Read the separate layout proof's revision, feature and cell.",
                "Get the observed final label placement from proof.",
            ),
            (BOOK,),
        ),
        Tool(
            "summary",
            ("list_map_revision_pair", "get_notebook_revision_index"),
            (
                "Read the filed revision pair, without opening the move ledger.",
                "Check which annotation revision pair is cataloged.",
            ),
            (BOOK,),
        ),
        Tool(
            "rebase",
            ("apply_note_rebase", "save_annotation_cell"),
            (
                "Move a practice note with one confirmed cell and ledger/proof refs.",
                "Rebase the note to a ledger cell verified by layout proof.",
            ),
            (
                BOOK,
                Parameter(("revision", "new_rev")),
                Parameter(("cell", "new_cell")),
                Parameter(("ledger_ref", "move_id")),
                Parameter(("proof_ref", "layout_id")),
            ),
        ),
    ),
    tasks=(
        *(
            _rebase_task(outcome)
            for outcome in (
                "revision_unknown",
                "anchor_missing",
                "split",
                "proof_conflict",
                "rebased",
            )
        ),
        Task(
            "source_only",
            (
                (
                    User(
                        (
                            "Where is the annotation currently anchored in {book}?",
                            "Read the original note anchor and revision for {book}.",
                            "Give me the exact old feature and cell for {book}, without moving it.",
                        )
                    ),
                    NOTE,
                    Assistant(("{note.feature} at {note.cell}, revision {note.rev}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ledger_only",
            (
                (
                    User(
                        (
                            "Read {book}'s ledger for {anchor} from {source} to {target}; don't move the note.",
                            "What moves are listed in {book} from {source} to {target} for exact anchor {anchor}?",
                            "For {anchor}, quote the {source} to {target} move entry in {book}. No change to the note.",
                        )
                    ),
                    Call(
                        "moves",
                        book="{book}",
                        source="{source}",
                        target="{target}",
                        anchor="{anchor}",
                    ),
                    Assistant(
                        ("Ledger: {result.moves}. Candidate cells: {result.cells}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "Read the final proof placement in {book}, not the move ledger.",
                            "What label and location are on {book}'s proof?",
                            "Give me the proof's feature, cell and revision for {book}, without touching the note.",
                        )
                    ),
                    PROOF,
                    Assistant(
                        (
                            "Proof {proof.ref} shows {proof.feature} at {proof.cell} in {proof.rev}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "revision_index",
            (
                (
                    User(
                        (
                            "Which revision pair does {book}'s catalog cover?",
                            "Check the cataloged from/to revisions in {book}.",
                            "I only need the listed revision pair for {book}, not the actual moves.",
                        )
                    ),
                    Call("summary", book="{book}"),
                    Assistant(
                        ("The catalog lists {result.source} to {result.target}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)


def _summary(book):
    mark, _, filed, *_ = BOOKS[book]
    return {"source": mark["rev"], "target": filed}


SIMULATIONS = {
    "annotation": (direct_case, _annotation),
    "moves": (direct_case, _moves),
    "placement": (direct_case, _placement),
    "summary": (direct_case, _summary),
    "rebase": (direct_case, _rebase),
}
