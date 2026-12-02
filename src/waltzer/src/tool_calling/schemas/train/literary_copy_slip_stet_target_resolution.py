"""Resolve a fictional stet against one cut without canceling another cut."""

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
    rng = Random(43717)
    words = (
        "wet",
        "steps",
        "under",
        "a",
        "quiet",
        "silver",
        "moon",
        "beyond",
        "the",
        "gate",
    )
    for ref, cut_id in zip(
        rng.sample(range(1000, 9999), 180), rng.sample(range(1000, 9999), 180)
    ):
        tokens = tuple(map(str, rng.sample(range(11, 99), 5)))
        cut = tokens[:3]
        scope = rng.choice((tokens[3:], tokens[:1] + tokens[3:4], cut))
        other = rng.choice((tokens[1:2], tokens[:1] + tokens[4:], tokens[4:]))
        restored = tuple(token for token in cut if token in scope)
        remaining = tuple(token for token in cut if token not in scope)
        # The compositor tracks actual restored and still-cut IDs separately.
        omit_restore, lose_other = rng.choice(
            ((False, False), (True, False), (False, True))
        )
        printed_restore, printed_cut = [], []
        for token in cut:
            destination = (
                printed_restore if token in scope and not omit_restore else printed_cut
            )
            destination.append(token)
        export = (
            tuple(printed_restore),
            tuple(printed_cut),
            other[1:] if lose_other else other,
        )
        yield (
            str(ref),
            (
                str(cut_id),
                scope,
                cut,
                other,
                restored,
                remaining,
                export,
                " ".join(
                    f"{token}:{word}"
                    for token, word in zip(tokens, rng.sample(words, 5))
                ),
            ),
        )


_SLIPS = dict(_records())
_CUTS = {record[0]: record[2:4] for record in _SLIPS.values()}


def _show(tokens):
    return " ".join(tokens) or "none"


def _stet(slip):
    cut_id, scope, *_ = _SLIPS[slip]
    return {"cut": cut_id, "stet": _show(scope)}


def _cut(cut):
    primary, other = _CUTS[cut]
    return {"delete": _show(primary), "other_cut": _show(other)}


def _tokens(slip):
    return {"copy": _SLIPS[slip][-1]}


def _stage(slip, restore):
    restored = _SLIPS[slip][4]
    if not restored or restore != _show(restored):
        raise ValueError("restore must be exactly the marked intersection")
    return {"status": "staged locally"}


def _receipt(slip):
    restored, remaining, other = _SLIPS[slip][6]
    return dict(
        zip(
            ("restored", "cut_remaining", "other_cut"),
            map(_show, (restored, remaining, other)),
        )
    )


def _cases(rng, count, *, stage=None, agrees=None):
    eligible = []
    for slip, (cut_id, _, cut, other, restored, remaining, export, _) in _SLIPS.items():
        coverage = "none" if not restored else "all" if restored == cut else "part"
        if (stage is None or stage == coverage) and (
            agrees is None or agrees == (export == (restored, remaining, other))
        ):
            eligible.append(
                dict(
                    slip=slip,
                    cut_id=cut_id,
                    restored=_show(restored),
                    remaining=_show(remaining),
                )
            )
    return rng.choices(eligible, k=count)


SLIP = Parameter(("slip", "copy_slip"))
CUT = Parameter(("cut", "deletion_mark"))
STET = Call("stet", slip="{slip}", save_as="note")
NAMED_CUT = Call("cut", cut="{cut_id}")
LINKED_CUT = Call("cut", cut="{note.cut}", save_as="deletions")
RECEIPT = Call("receipt", slip="{slip}", save_as="observed")
APPLY = User(
    (
        "On slip {slip}, stage the stet only where it overlaps its named cut, if anywhere. Keep both remaining cuts intact.",
        "For {slip}, locally undo only the part of the linked deletion explicitly stetted. Preserve its unmarked part and the other cut.",
        "Stage just the intersection of the stet and the deletion it names on {slip}, if nonempty. Don't cancel the independent cut.",
    )
)
VERIFY = User(
    (
        "Does the exported receipt for {slip} match what the stet and cuts require? Compare restored IDs and both remaining cuts. Don't edit.",
        "Audit slip {slip}: compare the compositor receipt to the expected restore and the two surviving deletion scopes. Read only.",
        "Check the actual restore and both cut scopes in {slip}'s receipt against the marks. Report agreement or mismatch, no staging.",
    )
)


def _apply_trace(scope):
    steps = (APPLY, STET, LINKED_CUT)
    if scope == "none":
        return (
            *steps,
            Assistant(
                (
                    "Nothing staged: the stet misses cut {note.cut}. Both cuts stay intact.",
                )
            ),
        )
    return (
        *steps,
        Call("stage", slip="{slip}", restore="{restored}"),
        Assistant(
            (
                "Staged restore {restored} against cut {note.cut} only. Its remaining IDs: {remaining}; other cut: {deletions.other_cut}.",
            )
        ),
    )


def _verify_trace(agrees):
    reply = (
        "The receipt agrees: restored {restored}; named cut left {remaining}; other cut {deletions.other_cut}."
        if agrees
        else "Receipt mismatch. Expected restore / cut left / other cut: {restored} / {remaining} / {deletions.other_cut}. Observed: {observed.restored} / {observed.cut_remaining} / {observed.other_cut}."
    )
    return (VERIFY, STET, LINKED_CUT, RECEIPT, Assistant((reply,)))


SIMULATIONS = {
    "stet": (direct_case, _stet),
    "cut": (direct_case, _cut),
    "tokens": (direct_case, _tokens),
    "stage": (direct_case, _stage),
    "receipt": (direct_case, _receipt),
}

SCHEMA = Schema(
    id="literary_copy_slip_stet_target_resolution",
    offer_all_tools=True,
    tools=(
        Tool(
            "stet",
            ("read_stet", "stet_scope"),
            (
                "Read explicit stet IDs and their linked cut.",
                "Find what the stet marks and which deletion it names.",
            ),
            (SLIP,),
        ),
        Tool(
            "cut",
            ("read_cut_marks", "deletion_scopes"),
            (
                "Read named and independent deletion IDs.",
                "Return both cut scopes, before stet.",
            ),
            (CUT,),
        ),
        Tool(
            "tokens",
            ("read_copy_tokens", "slip_token_key"),
            (
                "Map stable token IDs to original words.",
                "Read the slip's unedited text with IDs.",
            ),
            (SLIP,),
        ),
        Tool(
            "stage",
            ("stage_stet", "restore_mark_overlap"),
            (
                "Stage exact restored IDs against the linked cut only.",
                "Undo only the specified part of the named cut, locally.",
            ),
            (SLIP, Parameter(("restore", "restored_ids"))),
        ),
        Tool(
            "receipt",
            ("read_cut_receipt", "exported_cut_state"),
            (
                "Read observed restore and both cut scopes from the export.",
                "Fetch the compositor's separate receipt.",
            ),
            (SLIP,),
        ),
    ),
    tasks=(
        *(
            Task(f"stage_{scope}", (_apply_trace(scope),), partial(_cases, stage=scope))
            for scope in ("none", "part", "all")
        ),
        Task(
            "read_stet",
            (
                (
                    User(
                        (
                            "Which IDs does the stet on {slip} mark and which cut does it name?",
                            "Transcribe the stet on {slip} without reconciling it.",
                            "Find the raw stet scope and linked cut for slip {slip}.",
                        )
                    ),
                    STET,
                    Assistant(("Stet IDs: {note.stet}. Named cut: {note.cut}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_cut_marks",
            (
                (
                    User(
                        (
                            "Read deletion mark {cut_id} and the separate cut beside it; ignore any stet.",
                            "Which original token IDs are cut by {cut_id}, and which by the other mark?",
                            "Pull both deletion scopes from the record for cut {cut_id}, before any undo.",
                        )
                    ),
                    NAMED_CUT,
                    Assistant(
                        (
                            "Named cut: {result.delete}. Independent cut: {result.other_cut}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_token_key",
            (
                (
                    User(
                        (
                            "Show the original words and their stable IDs on {slip} before any marks.",
                            "What's the token key for slip {slip}? Don't apply deletions.",
                            "Read the unedited copy with token labels on {slip}.",
                        )
                    ),
                    Call("tokens", slip="{slip}"),
                    Assistant(("Original tokens: {result.copy}.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(task, (_verify_trace(agrees),), partial(_cases, agrees=agrees))
            for task, agrees in (
                ("receipt_agrees", True),
                ("receipt_differs", False),
            )
        ),
    ),
)
