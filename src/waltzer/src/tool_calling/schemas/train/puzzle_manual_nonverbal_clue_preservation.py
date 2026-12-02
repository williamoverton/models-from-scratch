"""Preserve gameplay-bearing icons without treating decoration as a rule."""

from functools import partial
from itertools import product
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


_PANELS = (
    "Turn order",
    "First move",
    "Final score",
    "Draw step",
    "Tiebreak",
    "Setup",
    "Endgame",
    "Resupply",
    "Bonus move",
    "Scoring chart",
    "Map key",
    "Trade step",
)
_SLOTS = ("margin", "heading", "diagram", "caption", "example")
_MARKS = (
    ("diamond", "skip the next draw"),
    ("ring", "keep the token"),
    ("star", "take another turn"),
    ("triangle", "reverse play order"),
)
_TARGET_STATES = ("symbol", "absent", "alternate", "cropped")
_CROPPED = "not visible in crop"


def _registry():
    fixtures = tuple(
        product(
            _PANELS,
            _SLOTS,
            _MARKS,
            ("rule", "decoration", "missing"),
            _TARGET_STATES,
            _TARGET_STATES[:3],
            (False, True),
        )
    )
    keys = iter(Random(1949).sample(range(0x10000, 0xFFFFF), 4 * len(fixtures)))
    rows = {}
    for panel, slot, (
        mark,
        meaning,
    ), legend_state, target_state, proof_state, open_review in fixtures:
        revision, legend, proof, voucher = (f"{next(keys):05x}" for _ in range(4))
        alternate = _MARKS[(_MARKS.index((mark, meaning)) + 1) % len(_MARKS)][0]
        icons = {
            "symbol": mark,
            "absent": "no icon",
            "alternate": alternate,
            "cropped": _CROPPED,
        }
        target, printed = icons[target_state], icons[proof_state]
        rows[revision] = (
            legend,
            proof,
            voucher,
            panel,
            slot,
            mark,
            meaning,
            legend_state,
            target,
            printed,
            open_review,
        )
    return rows


_REVISIONS = _registry()
_LEGENDS = {row[0]: row for row in _REVISIONS.values()}
_PROOFS = {row[1]: row for row in _REVISIONS.values()}
_VOUCHERS = {row[2]: row for row in _REVISIONS.values()}


def _target(revision):
    legend, proof, _, panel, slot, _, _, _, target, _, _ = _REVISIONS[revision]
    return {
        "panel": panel,
        "slot": slot,
        "icon": target,
        "legend": legend,
        "proof": proof,
    }


def _legend(legend):
    _, _, _, panel, slot, mark, meaning, state, _, _, _ = _LEGENDS[legend]
    if state == "missing":
        return f"No legend entry available for {panel}, {slot}."
    exact = f"means '{meaning}'" if state == "rule" else "is ornamental"
    # A mark at the neighboring location can carry a different meaning.
    neighbor = _SLOTS[(_SLOTS.index(slot) + 1) % len(_SLOTS)]
    nearby = "is ornamental" if state == "rule" else f"means '{meaning}'"
    return {slot: f"{mark} {exact}", neighbor: f"{mark} {nearby}"}


def _proof(proof):
    _, _, _, _, _, _, _, _, _, printed, _ = _PROOFS[proof]
    return {"icon": printed}


def _preview(revision):
    row = _REVISIONS[revision]
    target = _target(revision)
    del target["proof"]
    return {
        **target,
        **(
            {"voucher": row[2]}
            if row[-1]
            else {"hold": "Revision is closed to changes."}
        ),
    }


def _finding(row):
    mark, state, target = row[5], row[7], row[8]
    if state == "missing" or target == _CROPPED:
        return "context"
    if state == "decoration":
        return "decoration"
    return "preserved" if target == mark else "gap"


def _restore(voucher):
    row = _VOUCHERS[voucher]
    if not row[-1] or _finding(row) != "gap":
        return "No change queued."
    return f"Queued restoration of the {row[5]} at the target {row[4]}."


def _cases(rng, count, *, finding=None, open_review=None, no_gap=False):
    options = []
    for revision, row in _REVISIONS.items():
        observed = _finding(row)
        if finding is not None and observed != finding:
            continue
        if open_review is not None and row[-1] != open_review:
            continue
        if no_gap and observed == "gap":
            continue
        options.append(
            dict(revision=revision, legend=row[0], finding_text=_FINDINGS[observed])
        )
    return rng.sample(options, count)


def _audit_cases(rng, count, *, cropped):
    if cropped:
        revisions = [
            revision for revision, row in _REVISIONS.items() if row[8] == _CROPPED
        ]
        return [
            dict(
                revision=revision,
                audit_text="The crop doesn't show the editor slot, so I can't compare the two records.",
            )
            for revision in rng.sample(revisions, count)
        ]

    matches, differs = [], []
    for revision, row in _REVISIONS.items():
        target, printed = row[8:10]
        if target != _CROPPED:
            (matches if target == printed else differs).append(revision)
    match_count = (count + 1) // 2
    options = [
        dict(revision=revision, audit_text="The editor and proof agree.")
        for revision in rng.sample(matches, match_count)
    ]
    options.extend(
        dict(revision=revision, audit_text="The editor and proof disagree.")
        for revision in rng.sample(differs, count - match_count)
    )
    rng.shuffle(options)
    return options


_FINDINGS = {
    "context": "The legend or target view is incomplete. I can't tell whether the clue needs restoring.",
    "decoration": "The mark is ornamental at this location; the gameplay entry is for a different location.",
    "preserved": "The target preserves the exact mark that carries the source rule at this location.",
    "gap": "The source legend gives this mark a rule at this location, but the target is missing the exact mark.",
}
_REVIEW = User(
    (
        "Determine whether revision {revision} has lost a gameplay clue. Compare its icon to the source legend for that location.",
        "Check icon preservation in {revision} against the source legend. Distinguish layout decoration from a playable rule.",
        "For {revision}, read the target and source legend to tell me whether the original gameplay icon survived. Don't queue changes.",
    )
)
_CONDITIONAL = User(
    (
        "Queue icon restoration in {revision} only if the evidence confirms a missing or replaced rule-bearing icon and the revision is open.",
        "If {revision} lacks the exact gameplay mark at its source location, queue a restoration only if the revision still accepts changes.",
        "For {revision}, restore by queue only when both views establish a gameplay icon loss and the target isn't locked.",
    )
)
_VERIFY = User(
    (
        "Does print proof for {revision} match the target revision's icon at the indicated slot? Check both records.",
        "Compare the proof and editor view at the icon location in {revision}; just report what the two records establish.",
        "Verify the icon drawn in {revision} against its print proof. Don't assume that the proof matches the revision.",
    )
)
_TARGET = Call("target", revision="{revision}", save_as="target")
_LEGEND = Call("legend", legend="{target.legend}", save_as="source")


def _conditional(*tail):
    return (
        _CONDITIONAL,
        Call("preview", revision="{revision}", save_as="target"),
        _LEGEND,
        *tail,
    )


_REVISION = Parameter(("revision", "target_revision"))
_LEGEND_REF = Parameter(("legend", "source_key"))
_PROOF = Parameter(("proof", "press_capture"))
_VOUCHER = Parameter(("voucher", "restore_ref"))
SIMULATIONS = {
    "target": (direct_case, _target),
    "legend": (direct_case, _legend),
    "proof": (direct_case, _proof),
    "preview": (direct_case, _preview),
    "restore": (direct_case, _restore),
}
SCHEMA = Schema(
    id="puzzle_manual_nonverbal_clue_preservation",
    tools=(
        Tool(
            "target",
            ("read_target_icon", "get_revision_mark"),
            (
                "Read a target icon slot and linked legend and proof.",
                "Open the translated revision's icon view with evidence refs.",
            ),
            (_REVISION,),
        ),
        Tool(
            "legend",
            ("read_source_legend", "get_icon_key"),
            (
                "Read source legend entries for the indexed location and its neighbor.",
                "Fetch source meanings by icon location.",
            ),
            (_LEGEND_REF,),
        ),
        Tool(
            "proof",
            ("read_print_proof_icon", "fetch_press_mark"),
            (
                "Read the independent proof capture at the indexed slot.",
                "Read the mark actually printed in the proof.",
            ),
            (_PROOF,),
        ),
        Tool(
            "preview",
            ("preview_clue_restoration", "check_icon_change"),
            (
                "Show the target slot and whether a restore can be queued.",
                "Read icon evidence and return a restore voucher only if open.",
            ),
            (_REVISION,),
        ),
        Tool(
            "restore",
            ("queue_icon_restoration", "record_clue_fix"),
            (
                "Queue restoration of a lost rule-bearing icon using its voucher.",
                "Record an eligible target icon repair without editing the source.",
            ),
            (_VOUCHER,),
        ),
    ),
    tasks=(
        *(
            Task(
                f"review_{finding}",
                ((_REVIEW, _TARGET, _LEGEND, Assistant(("{finding_text}",))),),
                partial(_cases, finding=finding),
            )
            for finding in _FINDINGS
        ),
        *(
            Task(
                f"verify_{label}",
                (
                    (
                        _VERIFY,
                        _TARGET,
                        Call("proof", proof="{target.proof}"),
                        Assistant(
                            (
                                "Target: {target.icon}. Proof: {result.icon}. {audit_text}",
                            )
                        ),
                    ),
                ),
                partial(_audit_cases, cropped=cropped),
            )
            for label, cropped in (("readable_editor", False), ("cropped_editor", True))
        ),
        Task(
            "read_exact_legend",
            (
                (
                    User(
                        (
                            "Read the source legend at {legend}.",
                            "Which meanings are recorded in icon key {legend}?",
                            "Look up source key {legend} without checking the target revision.",
                        )
                    ),
                    Call("legend", legend="{legend}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "restore_gameplay_icon",
            (
                _conditional(
                    Call("restore", voucher="{target.voucher}"),
                    Assistant(("{finding_text} {result}",)),
                ),
            ),
            partial(_cases, finding="gap", open_review=True),
        ),
        Task(
            "closed_revision",
            (
                _conditional(
                    Assistant(
                        (
                            "{finding_text} Revision is closed, so I didn't queue restoration.",
                        )
                    )
                ),
            ),
            partial(_cases, finding="gap", open_review=False),
        ),
        Task(
            "hold_icon",
            (
                _conditional(
                    Assistant(("{finding_text} I didn't queue a restoration.",))
                ),
            ),
            partial(_cases, no_gap=True),
        ),
    ),
    offer_all_tools=True,
)
