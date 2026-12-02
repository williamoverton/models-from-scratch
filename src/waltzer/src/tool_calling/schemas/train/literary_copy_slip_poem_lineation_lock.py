"""Apply exact character approvals without reflowing fictional poem proofs."""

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


_COPY = (
    ("the reedd", 9, "d", "s"),
    ("blue skie;", 10, ";", ":"),
    ("an echo?", 8, "?", "."),
    ("under silt,", 11, ",", ";"),
    ("a river's", 8, "'", "’"),
    ("lone bare", 6, "b", "h"),
)


def _records():
    rng = Random(57041)
    for slip, proof in zip(
        rng.sample(range(1000, 9999), 240), rng.sample(range(1000, 9999), 240)
    ):
        text, at, old, new = rng.choice(_COPY)
        left, line, right = rng.sample(range(11, 99), 3)
        breaks = f"B{left}/L{line}/B{right}"
        current, previous = map(str, rng.sample(range(11, 99), 2))
        approved = rng.choice((current, previous))
        reflow = rng.choice(
            ("none", f"join at B{left}", f"join at B{right}", f"split L{line}")
        )
        fixed = text[: at - 1] + new + text[at:]
        glyph_was_set = rng.choice((True, True, False))
        observed_text = "".join(
            new if glyph_was_set and index == at else glyph
            for index, glyph in enumerate(text, 1)
        )
        observed_breaks = rng.choice(
            (breaks, breaks, f"B{left}/L{line}", f"B{right}/L{line}/B{left}")
        )
        yield (
            str(slip),
            (
                str(proof),
                current,
                approved,
                text,
                str(at),
                old,
                new,
                breaks,
                reflow,
                fixed,
                observed_text,
                observed_breaks,
            ),
        )


_SLIPS = dict(_records())
_PROOFS = {record[0]: record for record in _SLIPS.values()}


def _approval(slip):
    _, _, revision, _, at, old, new, *_ = _SLIPS[slip]
    return {"rev": revision, "at": at, "from": old, "to": new}


def _proof(proof):
    _, revision, _, text, _, _, _, breaks, *_ = _PROOFS[proof]
    return {"rev": revision, "line": text, "breaks": breaks}


def _layout(slip):
    return {"unsigned_reflow": _SLIPS[slip][8]}


def _stage(slip, revision, at, char):
    _, current, approved, text, offset, old, new, _, _, fixed, *_ = _SLIPS[slip]
    if (
        revision != current
        or revision != approved
        or at != offset
        or char != new
        or text[int(at) - 1] != old
    ):
        raise ValueError("current proof must match the exact signed correction")
    return {"line": fixed, "lineation": "unchanged"}


def _export(slip):
    *_, text, breaks = _SLIPS[slip]
    return {"line": text, "breaks": breaks}


def _cases(rng, count, *, applies=None, reflows=None, agrees=None):
    eligible = []
    for slip, (
        proof,
        current,
        approved,
        *_,
        breaks,
        reflow,
        fixed,
        observed_text,
        observed_breaks,
    ) in _SLIPS.items():
        if applies is not None and applies != (current == approved):
            continue
        if reflows is not None and reflows != (reflow != "none"):
            continue
        differences = []
        if observed_text != fixed:
            differences.append("line text")
        if observed_breaks != breaks:
            differences.append("break tokens")
        if agrees is not None and agrees != (not differences):
            continue
        eligible.append(
            dict(
                slip=slip,
                proof=proof,
                expected=fixed,
                differences=" and ".join(differences),
            )
        )
    return rng.choices(eligible, k=count)


SLIP = Parameter(("slip", "poem_slip"))
PROOF = Parameter(("proof", "proof_ref"))
APPROVAL = Call("approval", slip="{slip}", save_as="signed")
PROOF_READ = Call("proof", proof="{proof}", save_as="page")
LAYOUT = Call("layout", slip="{slip}", save_as="layout")
EXPORT = Call("export", slip="{slip}", save_as="observed")
APPLY = User(
    (
        "For slip {slip} on proof {proof}, stage the exact correction only if signed for this proof. Keep every break, even if layout suggests reflow.",
        "Apply {slip}'s signed character edit to {proof} locally if it applies. Check layout notes but don't join or split lines.",
        "On proof {proof}, stage only the exact approved character from {slip} if current. Any reflow note is advisory; keep the break tokens.",
    )
)
VERIFY = User(
    (
        "Check the local draft for approved slip {slip} on proof {proof}. Compare its text and breaks with the signed character-only result.",
        "Audit the export for {slip} against proof {proof} plus its approved correction. Check both the line and break IDs; no edits.",
        "Does the draft for {slip} contain exactly the correction on {proof} without reflow? Verify the exported line and break tokens.",
    )
)


def _apply_trace(applies, reflows):
    steps = (APPLY, APPROVAL, PROOF_READ, LAYOUT)
    layout = " Ignored unsigned reflow: {layout.unsigned_reflow}." if reflows else ""
    if not applies:
        return (
            *steps,
            Assistant(
                (
                    "No edit: approval is for revision {signed.rev}, not {page.rev}."
                    + layout,
                )
            ),
        )
    return (
        *steps,
        Call(
            "stage",
            slip="{slip}",
            revision="{page.rev}",
            at="{signed.at}",
            char="{signed.to}",
        ),
        Assistant(
            ("Staged '{result.line}' with breaks {page.breaks} intact." + layout,)
        ),
    )


def _verify_trace(agrees):
    steps = (VERIFY, APPROVAL, PROOF_READ)
    if agrees is None:
        return (
            *steps,
            Assistant(
                (
                    "Cannot verify this draft against the signoff: it is for revision {signed.rev}, not {page.rev}.",
                )
            ),
        )
    reply = (
        "The draft agrees: '{observed.line}', with break sequence {observed.breaks}."
        if agrees
        else "Mismatch in {differences}. Expected '{expected}' with {page.breaks}; export has '{observed.line}' with {observed.breaks}."
    )
    return (*steps, EXPORT, Assistant((reply,)))


SIMULATIONS = {
    "approval": (direct_case, _approval),
    "proof": (direct_case, _proof),
    "layout": (direct_case, _layout),
    "stage": (direct_case, _stage),
    "export": (direct_case, _export),
}

SCHEMA = Schema(
    id="literary_copy_slip_poem_lineation_lock",
    offer_all_tools=True,
    tools=(
        Tool(
            "approval",
            ("read_character_signoff", "signed_glyph_edit"),
            (
                "Read approved revision and exact 1-based glyph edit.",
                "Get signed character position, old and new glyphs.",
            ),
            (SLIP,),
        ),
        Tool(
            "proof",
            ("read_poem_proof", "proof_line_tokens"),
            (
                "Read current line, revision and break tokens.",
                "Get the original line and its ordered break IDs.",
            ),
            (PROOF,),
        ),
        Tool(
            "layout",
            ("read_reflow_note", "layout_suggestion"),
            (
                "Read unsigned layout recommendations.",
                "Get proposed joins or splits, not edit authority.",
            ),
            (SLIP,),
        ),
        Tool(
            "stage",
            ("stage_glyph_edit", "stage_locked_character"),
            (
                "Stage one exact signed glyph; retain breaks.",
                "Stage an approved character at a 1-based position, no reflow.",
            ),
            (
                SLIP,
                Parameter(("revision", "proof_revision")),
                Parameter(("at", "char_position")),
                Parameter(("char", "new_glyph")),
            ),
        ),
        Tool(
            "export",
            ("read_poem_export", "observed_lineation"),
            (
                "Read the independently exported line and break IDs.",
                "Get draft text and observed break tokens.",
            ),
            (SLIP,),
        ),
    ),
    tasks=(
        *(
            Task(
                f"apply_{status}_{layout}",
                (_apply_trace(applies, reflows),),
                partial(_cases, applies=applies, reflows=reflows),
            )
            for status, applies in (("current", True), ("stale", False))
            for layout, reflows in (("plain", False), ("conflict", True))
        ),
        Task(
            "read_signoff",
            (
                (
                    User(
                        (
                            "Read the signed character correction for {slip}; don't apply it.",
                            "What position and glyph change are approved on slip {slip}, and for which revision?",
                            "Transcribe {slip}'s approval only, including its proof revision and exact character edit.",
                        )
                    ),
                    APPROVAL,
                    Assistant(
                        (
                            "Revision {signed.rev}, character {signed.at}: '{signed.from}' → '{signed.to}'.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_proof",
            (
                (
                    User(
                        (
                            "Read the current line and break IDs in proof {proof}, as printed.",
                            "For {proof}, give me the current revision, target line, and its break tokens.",
                            "What is the current lineation at the marked line in {proof}? Include the line and revision.",
                        )
                    ),
                    PROOF_READ,
                    Assistant(
                        (
                            "Revision {page.rev}: '{page.line}'. Break/line IDs: {page.breaks}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_layout",
            (
                (
                    User(
                        (
                            "What does the unsigned layout note on {slip} recommend? Don't apply it.",
                            "Is there a reflow suggestion for slip {slip}? Just read the note.",
                            "Pull the compositor's proposed join or split for {slip}, if recorded.",
                        )
                    ),
                    LAYOUT,
                    Assistant(
                        ("Unsigned reflow suggestion: {layout.unsigned_reflow}.",)
                    ),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                task,
                (_verify_trace(agrees),),
                partial(_cases, applies=True, agrees=agrees),
            )
            for task, agrees in (
                ("draft_agrees", True),
                ("draft_differs", False),
            )
        ),
        Task(
            "draft_missing_applicable_signoff",
            (_verify_trace(None),),
            partial(_cases, applies=False),
        ),
    ),
)
