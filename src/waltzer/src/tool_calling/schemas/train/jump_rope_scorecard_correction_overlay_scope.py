"""Scope archived correction overlays without altering the underlying scores."""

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


MARKS = ("hook", "double line", "small cross")
SCOPES = ("cell", "row")


def _authorized_scope(edition, note):
    if note["edition"] == edition and note["scope"] in SCOPES:
        return note["scope"]
    return None


def _archive():
    rng = Random(47043)
    editions = [f"D{n}" for n in rng.sample(range(100, 900), 8)]
    keys = [(edition, mark) for edition in editions for mark in MARKS]
    dispositions = ["cell", "row", "undecided", "other edition"] * 6
    rng.shuffle(dispositions)
    notes = {}
    for (edition, mark), scope in zip(keys, dispositions):
        if scope == "other edition":
            note_edition = rng.choice([other for other in editions if other != edition])
            notes[edition, mark] = {
                "edition": note_edition,
                "scope": rng.choice(SCOPES),
            }
        else:
            notes[edition, mark] = {"edition": edition, "scope": scope}
    anchors, overlays, proofs = {}, {}, {}
    pools = {scope: [] for scope in (*SCOPES, "hold")}
    refs = iter(rng.sample(range(1000, 99999), 4 * 30 * len(keys)))
    for edition, mark in keys * 30:
        anchor, overlay, proof, memo = (f"{prefix}{next(refs)}" for prefix in "AOPM")
        row, col = rng.randint(1, 18), rng.randint(1, 3)
        anchors[anchor] = {
            "edition": edition,
            "mark": mark,
            "row": row,
            "column": col,
            "overlay": overlay,
        }
        note = notes[edition, mark]
        scope = _authorized_scope(edition, note) or "hold"
        pools[scope].append((anchor, memo))
        addresses = [f"{row}:{c}" for c in (1, 2, 3)]
        actual = rng.choice((addresses, [addresses[col - 1]]))
        alternatives = (addresses, *([address] for address in addresses))
        overlays[overlay] = {
            "cells": rng.choice((actual, actual, actual, *alternatives)),
            "proof": proof,
        }
        proofs[proof] = {"cells": rng.choice((actual, actual, actual, *alternatives))}
    return notes, anchors, overlays, proofs, pools


NOTES, ANCHORS, OVERLAYS, PROOFS, POOLS = _archive()
ALL = tuple(ref for pool in POOLS.values() for ref in pool)


def _anchor(anchor):
    return ANCHORS[anchor]


def _note(edition, mark):
    return NOTES[edition, mark]


def _stage(anchor, scope, memo):
    entry = ANCHORS.get(anchor)
    if entry is None:
        return {"error": "Unknown correction anchor."}
    edition = entry["edition"]
    authorized = _authorized_scope(edition, _note(edition, entry["mark"]))
    if authorized is None or scope != authorized:
        return {
            "error": "Requested scope is not supported by the exact-edition desk note."
        }
    return {"draft": f"{memo} / {anchor} / {scope}"}


def _overlay(overlay):
    return OVERLAYS[overlay]


def _proof(proof):
    return PROOFS[proof]


def _cases(rng, count, *, scope=None):
    for anchor, memo in rng.sample(ALL if scope is None else POOLS[scope], count):
        entry = ANCHORS[anchor]
        overlay = OVERLAYS[entry["overlay"]]
        proof = overlay["proof"]
        observed = PROOFS[proof]["cells"]
        listed = overlay["cells"]
        note = NOTES[entry["edition"], entry["mark"]]
        if note["edition"] != entry["edition"]:
            hold = f"The desk note is for {note['edition']}, not {entry['edition']}."
        else:
            hold = f"The desk note for {entry['edition']} doesn't settle scope."
        yield {
            "anchor": anchor,
            "memo": memo,
            **entry,
            "proof": proof,
            "hold": hold,
            "listed": ", ".join(listed),
            "observed": ", ".join(observed),
            "agreement": "agree" if listed == observed else "disagree",
        }


AUTHORIZE = User(
    (
        "Stage correction memo {memo} as an overlay at {anchor}, only at the scope set by the exact-edition desk note.",
        "Use {anchor} for memo {memo}. Draft the overlay only if that edition's note settles cell vs row.",
        "Attach {memo} in a draft overlay for {anchor} if the desk note for its own edition confirms the scope.",
    )
)
ANCHOR = Call("anchor", anchor="{anchor}", save_as="location")
NOTE = Call(
    "note", edition="{location.edition}", mark="{location.mark}", save_as="desk"
)


def _draft(scope):
    if scope == "hold":
        tail = (Assistant(("{hold} No overlay drafted.",)),)
    else:
        tail = (
            Call(
                "stage",
                anchor="{anchor}",
                scope="{desk.scope}",
                memo="{memo}",
                save_as="receipt",
            ),
            Assistant(
                ("Staged the overlay draft: {receipt.draft}. Scores are unchanged.",)
            ),
        )
    return Task(
        f"draft_{scope}",
        ((AUTHORIZE, ANCHOR, NOTE, *tail),),
        partial(_cases, scope=scope),
    )


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


SCHEMA = Schema(
    id="jump_rope_scorecard_correction_overlay_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "anchor",
            ("locate_correction_mark", "read_mark_anchor"),
            (
                "Read a mark's exact edition and row/column.",
                "Locate an archived correction mark and its overlay record.",
            ),
            (Parameter(("anchor", "mark_ref")),),
        ),
        Tool(
            "note",
            ("read_scope_note", "lookup_desk_scope"),
            (
                "Read the desk note for an edition and mark; check its returned edition.",
                "Find the desk's cell-versus-row instruction for a marked printing.",
            ),
            (Parameter(("edition", "printing")), Parameter(("mark", "glyph"))),
        ),
        Tool(
            "stage",
            ("draft_correction_overlay", "stage_mark_memo"),
            (
                "Stage a memo overlay at the anchor's cell or full row.",
                "Attach a memo in a cell- or row-scoped draft; scores stay unchanged.",
            ),
            (
                Parameter(("anchor", "mark_ref")),
                Parameter(("scope", "coverage")),
                Parameter(("memo", "memo_ref")),
            ),
        ),
        Tool(
            "overlay",
            ("read_overlay_index", "listed_overlay_cells"),
            (
                "Read cells listed for an existing overlay.",
                "Get indexed coverage and proof reference for an overlay.",
            ),
            (Parameter(("overlay", "overlay_ref")),),
        ),
        Tool(
            "proof",
            ("inspect_overlay_proof", "observed_overlay_cells"),
            (
                "Read independently observed overlay cells from a proof.",
                "Inspect which row:column positions the proof actually shows.",
            ),
            (Parameter(("proof", "proof_ref")),),
        ),
    ),
    tasks=(
        *(_draft(scope) for scope in (*SCOPES, "hold")),
        _task(
            "locate_anchor",
            (
                "At what row and column is archive mark {anchor}? Don't stage anything.",
                "Find the coordinates and print edition for correction mark {anchor}.",
                "I need the source location of {anchor}, not an overlay change.",
            ),
            ANCHOR,
            Assistant(
                (
                    "The {location.mark} is on {location.edition}, row {location.row}, column {location.column}.",
                )
            ),
        ),
        _task(
            "read_desk",
            (
                "Pull the desk scope note for {mark} on {edition}. Report what it actually says.",
                "For {edition}'s {mark} symbol, what scope and edition does the note return?",
                "Look for a desk instruction for mark {mark} in printing {edition}; don't draft anything.",
            ),
            Call("note", edition="{edition}", mark="{mark}", save_as="desk"),
            Assistant(
                (
                    "The returned note lists {desk.scope} for {desk.edition}. It only applies if that is the requested edition, {edition}.",
                )
            ),
        ),
        _task(
            "audit_coverage",
            (
                "Does the proof agree with the listed affected cells of overlay {overlay}? No edits.",
                "Compare existing overlay {overlay}'s coverage with the proof linked from its index.",
                "Audit which cells overlay {overlay} touches: compare index versus proof.",
            ),
            Call("overlay", overlay="{overlay}", save_as="listing"),
            Call("proof", proof="{listing.proof}", save_as="proof_read"),
            Assistant(
                ("Index: {listed}. Proof: {observed}. The two reads {agreement}.",)
            ),
        ),
        _task(
            "inspect_proof",
            (
                "Which cells actually show an overlay on proof {proof}?",
                "Read visible coverage from {proof}; ignore the catalog description.",
                "Give me the observed row:column cells on proof {proof} only.",
            ),
            Call("proof", proof="{proof}", save_as="proof_read"),
            Assistant(("The proof shows overlay coverage at {observed}.",)),
        ),
    ),
)
SIMULATIONS = {
    "anchor": (direct_case, _anchor),
    "note": (direct_case, _note),
    "stage": (direct_case, _stage),
    "overlay": (direct_case, _overlay),
    "proof": (direct_case, _proof),
}
