"""Resolve physical foldout panels using scoped labels and an independent scan."""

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
    rng = Random(76821)
    states = ("match", "conflict", "missing_scan", "ambiguous")
    pool_size = 192
    refs = iter(rng.sample(range(1000, 10000), len(states) * pool_size * 8))
    diagrams, scans, notes, pools = {}, {}, {}, {}
    for state in states:
        pool = pools[state] = []
        for _ in range(pool_size):
            brochure, sleeve, first, second, third, ghost, note, previous = (
                f"{prefix}{next(refs)}" for prefix in "BSPPPPNN"
            )
            label = rng.choice(
                ("Map", "Route", "Key", "List", "Index", "Plan", "Legend", "Guide")
            )
            anchor, alternate = rng.sample(
                (
                    "outer flap",
                    "inner gate",
                    "back wing",
                    "central hinge",
                    "front gate",
                    "left return",
                    "right return",
                ),
                2,
            )
            entries = [
                (anchor, label, first),
                (alternate, label, second),
                (anchor, "Credits", third),
            ]
            physical = entries.copy()
            if state == "ambiguous":
                entries.append((anchor, label, ghost))
            elif state == "conflict":
                physical[0] = (anchor, label, ghost)
            elif state == "missing_scan":
                del physical[0]
            diagrams[brochure] = (sleeve, entries)
            scans[sleeve] = physical
            notes[(brochure, note)] = None
            notes[(brochure, previous)] = rng.choice((None, second, third))
            pool.append(
                {
                    "brochure": brochure,
                    "sleeve": sleeve,
                    "anchor": anchor,
                    "label": label,
                    "note": note,
                    "previous": previous,
                }
            )
    return diagrams, scans, notes, pools


DIAGRAMS, SCANS, NOTES, POOLS = _fixtures()


def _at(entries, anchor, label):
    return [
        panel
        for scope, caption, panel in entries
        if scope == anchor and caption == label
    ]


def _diagram(brochure, anchor, label):
    sleeve, entries = DIAGRAMS[brochure]
    return {"sleeve": sleeve, "panels": _at(entries, anchor, label)}


def _scan(sleeve, anchor, label):
    return {"panels": _at(SCANS[sleeve], anchor, label)}


def _anchors(brochure, label):
    _, entries = DIAGRAMS[brochure]
    return {
        "anchors": ", ".join(
            sorted({scope for scope, caption, _ in entries if caption == label})
        )
    }


def _attach(brochure, sleeve, anchor, label, note):
    diagram = _diagram(brochure, anchor, label)
    candidates = diagram["panels"]
    if (
        (brochure, note) not in NOTES
        or NOTES[brochure, note] is not None
        or diagram["sleeve"] != sleeve
        or len(candidates) != 1
        or candidates != _scan(sleeve, anchor, label)["panels"]
    ):
        return {"status": "not attached"}
    return {"status": "attached", "panel": candidates[0]}


def _attachment(brochure, note):
    return {"panel": NOTES.get((brochure, note)) or "none"}


def _cases(rng, count, *, states=tuple(POOLS)):
    pool = tuple(case for state in states for case in POOLS[state])
    yield from rng.sample(pool, count)


LINK = User(
    (
        "Attach new note {note} on brochure {brochure} to '{label}' at the {anchor} only if the diagram and scan identify the same single physical panel.",
        "For {brochure}, link new note {note} to '{label}' at the {anchor}. Require unique panel agreement between layout and scan.",
        "File new note {note} on '{label}' at the {anchor} in {brochure}, but only with one matching panel ID in both the plan and the scan.",
    )
)
SCOPE = {"anchor": "{anchor}", "label": "{label}"}
DIAGRAM = Call("diagram", brochure="{brochure}", **SCOPE, save_as="plan")
SCAN = Call("scan", sleeve="{plan.sleeve}", **SCOPE)
ANCHORS = Call("anchors", brochure="{brochure}", label="{label}")
ATTACH = Call(
    "attach",
    brochure="{brochure}",
    sleeve="{plan.sleeve}",
    **SCOPE,
    note="{note}",
    save_as="receipt",
)


def _link(state, calls, reply):
    return Task(
        state, ((LINK, *calls, Assistant((reply,))),), partial(_cases, states=(state,))
    )


BROCHURE = Parameter(("brochure", "foldout_ref"))
SLEEVE = Parameter(("sleeve", "scan_set"))
LABEL = Parameter(("label", "panel_heading"))
ANCHOR = Parameter(("anchor", "fold_position"))
NOTE = Parameter(("note", "annotation"))
SCHEMA = Schema(
    id="exhibition_brochure_edition_foldout_panel_identifier",
    tools=(
        Tool(
            "diagram",
            ("read_fold_diagram", "layout_panel_candidates"),
            (
                "Read panel IDs for a label at one diagram anchor.",
                "Find scoped diagram candidates and their scan set.",
            ),
            (BROCHURE, ANCHOR, LABEL),
        ),
        Tool(
            "scan",
            ("inspect_foldout_scan", "read_physical_panel_marks"),
            (
                "Read scanned physical panel marks for a scoped label.",
                "Check panel IDs on the actual folded copy.",
            ),
            (SLEEVE, ANCHOR, LABEL),
        ),
        Tool(
            "anchors",
            ("list_label_anchors", "find_fold_positions"),
            (
                "List fold positions with this heading.",
                "Find anchors for a repeated label on one brochure.",
            ),
            (BROCHURE, LABEL),
        ),
        Tool(
            "attach",
            ("attach_panel_note", "file_verified_annotation"),
            (
                "Attach the note only on unique diagram/scan agreement.",
                "Save a note at a verified physical panel.",
            ),
            (BROCHURE, SLEEVE, ANCHOR, LABEL, NOTE),
        ),
        Tool(
            "attachment",
            ("read_note_panel", "find_current_annotation_target"),
            (
                "Read a note's currently filed panel ID.",
                "Look up the physical panel already linked to a note.",
            ),
            (BROCHURE, NOTE),
        ),
    ),
    tasks=(
        _link(
            "match",
            (DIAGRAM, SCAN, ATTACH),
            "Attached {note} to physical panel {receipt.panel}.",
        ),
        _link(
            "conflict",
            (DIAGRAM, SCAN),
            "Layout shows {plan.panels}, but the copy shows {result.panels}. Nothing attached.",
        ),
        _link(
            "missing_scan",
            (DIAGRAM, SCAN),
            "The scan doesn't show an ID at that anchor. Nothing attached.",
        ),
        _link(
            "ambiguous",
            (DIAGRAM,),
            "The diagram has multiple panels at that heading and anchor: {plan.panels}. Nothing attached.",
        ),
        Task(
            "unscoped",
            (
                (
                    User(
                        (
                            "Attach {note} in {brochure} to the panel labeled '{label}'.",
                            "Please place note {note} on '{label}' in foldout {brochure}.",
                            "Link '{label}' to note {note} on brochure {brochure}.",
                        )
                    ),
                    ANCHORS,
                    Assistant(
                        (
                            "'{label}' occurs at {result.anchors}. Which fold position should I use? Nothing attached.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "diagram_only",
            (
                (
                    User(
                        (
                            "Read the diagram ID for '{label}' at the {anchor} of {brochure}; not page numbers.",
                            "What panels does the fold plan list under '{label}' at the {anchor} in {brochure}?",
                            "Get the layout candidates for {brochure}, {anchor}, '{label}', without checking the scan.",
                        )
                    ),
                    DIAGRAM,
                    Assistant(("Diagram panel IDs: {plan.panels}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scan_only",
            (
                (
                    User(
                        (
                            "Read the physically marked panel ID for '{label}' at the {anchor} in scan sleeve {sleeve}.",
                            "What panel IDs are visible under '{label}' at the {anchor} in {sleeve}? Ignore pagination.",
                            "Look at {sleeve}, not the diagram: which marks identify '{label}' at the {anchor}?",
                        )
                    ),
                    Call("scan", sleeve="{sleeve}", **SCOPE),
                    Assistant(("Scanned panel IDs: {result.panels}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "attachment_only",
            (
                (
                    User(
                        (
                            "Which panel, if any, already carries note {previous} on {brochure}?",
                            "Read the filed panel for note {previous} in {brochure}; don't move it.",
                            "Check the current attachment for {brochure} / {previous}.",
                        )
                    ),
                    Call("attachment", brochure="{brochure}", note="{previous}"),
                    Assistant(("Filed panel: {result.panel}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("diagram", _diagram),
        ("scan", _scan),
        ("anchors", _anchors),
        ("attach", _attach),
        ("attachment", _attachment),
    )
}
