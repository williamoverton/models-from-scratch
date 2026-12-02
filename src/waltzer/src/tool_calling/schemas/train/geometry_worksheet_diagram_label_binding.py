"""Bind diagram labels only within a confirmed page, figure, and revision."""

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


_FIGURES = tuple(product((str(n) for n in range(2, 14)), ("I", "II", "III")))
_EDITIONS = ("R2", "R3", "R4")
_LETTERS = ("A", "B", "C", "P", "Q")
_ANCHORS = ("left vertex", "right vertex", "top vertex", "arc endpoint", "interior dot")
_rng = Random(32431)
_REVISIONS = {
    key: tuple(sorted(_rng.sample(_EDITIONS, _rng.choice((2, 3)))))
    for key in product(_FIGURES, _LETTERS)
}
_ART = {
    ((page, figure, revision), letter): _rng.choice(_ANCHORS)
    for ((page, figure), letter), revisions in _REVISIONS.items()
    for revision in revisions
}
_TYPES = {
    key: (
        _rng.choice(tuple(a for a in _ANCHORS if a != anchor))
        if _rng.random() < 0.32
        else anchor
    )
    for key, anchor in _ART.items()
}
_RECEIPTS = dict(
    zip(
        _ART,
        (f"b{n:x}" for n in _rng.sample(range(4096, 65536), len(_ART))),
        strict=True,
    )
)
_INDEX_READBACK = {
    _RECEIPTS[key]: (
        _rng.choice(tuple(a for a in _ANCHORS if a != anchor))
        if _rng.random() < 0.23
        else anchor
    )
    for key, anchor in _ART.items()
    if _TYPES[key] == anchor
}
_BUCKETS = {
    "all": tuple(_ART),
    "agree": tuple(key for key in _ART if _ART[key] == _TYPES[key]),
    "conflict": tuple(key for key in _ART if _ART[key] != _TYPES[key]),
}


def _art(page, figure, revision, letter):
    return {"anchor": _ART[(page, figure, revision), letter]}


def _typeset(page, figure, revision, letter):
    return {"anchor": _TYPES[(page, figure, revision), letter]}


def _revisions(page, figure, letter):
    return {"revisions": ", ".join(_REVISIONS[(page, figure), letter])}


def _bind(page, figure, revision, letter, anchor):
    key = ((page, figure, revision), letter)
    if not _ART[key] == _TYPES[key] == anchor:
        raise ValueError("Binding requires matching anchor evidence")
    return {"receipt": _RECEIPTS[key]}


def _audit(receipt, expected):
    observed = _INDEX_READBACK[receipt]
    finding = (
        f"Index confirms {observed}."
        if observed == expected
        else f"Index shows {observed}, not {expected}."
    )
    return {"finding": finding}


def _cases(rng, count, *, mode="all"):
    for (page, figure, revision), letter in rng.choices(_BUCKETS[mode], k=count):
        yield dict(page=page, figure=figure, revision=revision, letter=letter)


_EXACT = dict(
    page="{page}", figure="{figure}", revision="{revision}", letter="{letter}"
)
_FIND = User(
    (
        "Page {page}, figure {figure}, {revision}: bind {letter} only if artwork and typeset anchors agree; then check index readback.",
        "For {letter} on p. {page} fig. {figure} ({revision}), save an agreed art/typeset anchor and verify the saved entry. If they differ, leave it alone.",
        "Cross-check art against type on page {page}, fig. {figure}, {revision} for {letter}. Catalogue and verify only on an exact anchor match.",
    )
)
_CHECK = (
    Call("art", save_as="art", **_EXACT),
    Call("typeset", save_as="typeset", **_EXACT),
)

PAGE = Parameter(("page", "sheet_page"))
FIGURE = Parameter(("figure", "diagram"))
REVISION = Parameter(("revision", "edition"))
LETTER = Parameter(("letter", "label"))
_SCOPE_PARAMS = (PAGE, FIGURE, REVISION, LETTER)
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("art", _art),
        ("typeset", _typeset),
        ("revisions", _revisions),
        ("bind", _bind),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "geometry_worksheet_diagram_label_binding",
    (
        Tool(
            "art",
            ("art_anchor", "read_illustration_label"),
            (
                "Read a label's artwork anchor.",
                "Find the label attachment in source art.",
            ),
            _SCOPE_PARAMS,
        ),
        Tool(
            "typeset",
            ("typeset_anchor", "read_proof_label"),
            (
                "Read the anchor in the typesetter proof.",
                "Look up the proof's label attachment.",
            ),
            _SCOPE_PARAMS,
        ),
        Tool(
            "revisions",
            ("label_revisions", "list_label_editions"),
            (
                "List revisions carrying a label on one figure.",
                "Find editions with this page, figure and letter.",
            ),
            (PAGE, FIGURE, LETTER),
        ),
        Tool(
            "bind",
            ("save_label_binding", "catalogue_anchor"),
            (
                "Record an agreed anchor in the diagram index.",
                "Save one revision-scoped label attachment.",
            ),
            (*_SCOPE_PARAMS, Parameter(("anchor", "attachment"))),
        ),
        Tool(
            "audit",
            ("audit_label_index", "verify_binding_readback"),
            (
                "Compare indexed readback with the expected anchor.",
                "Check an observed binding against its expected attachment.",
            ),
            (
                Parameter(("receipt", "binding_receipt")),
                Parameter(("expected", "expected_anchor")),
            ),
        ),
    ),
    (
        Task(
            "agree_and_bind",
            (
                (
                    _FIND,
                    *_CHECK,
                    Call("bind", save_as="saved", anchor="{art.anchor}", **_EXACT),
                    Call(
                        "audit", receipt="{saved.receipt}", expected="{typeset.anchor}"
                    ),
                    Assistant(("Receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="agree"),
        ),
        Task(
            "hold_conflict",
            (
                (
                    _FIND,
                    *_CHECK,
                    Assistant(
                        (
                            "Not saved: art says {art.anchor}; the proof says {typeset.anchor}.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="conflict"),
        ),
        Task(
            "read_art",
            (
                (
                    User(
                        (
                            "What anchor does the art use for {letter} on page {page}, figure {figure}, {revision}?",
                            "Check source art only: page {page} / figure {figure} / {revision}, label {letter}.",
                            "On the illustration for {revision}, p. {page} fig. {figure}, where is {letter} attached?",
                        )
                    ),
                    Call("art", **_EXACT),
                    Assistant(
                        ("The artwork attaches {letter} to the {result.anchor}.",)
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
                            "Where does the typesetter proof attach {letter} on page {page}, figure {figure}, {revision}?",
                            "I need the proof anchor, not the artwork, for {letter}: p. {page} fig. {figure} ({revision}).",
                            "Look up just the typeset attachment for {letter}, {revision}, page {page}, figure {figure}.",
                        )
                    ),
                    Call("typeset", **_EXACT),
                    Assistant(("The proof attaches {letter} to the {result.anchor}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "need_edition",
            (
                (
                    User(
                        (
                            "Catalogue {letter} on page {page}, figure {figure}; I can't tell which revision. What are the choices?",
                            "I want to file {letter} for page {page}, figure {figure}, but I'm missing the edition. Which editions carry it?",
                            "Before binding {letter} on p. {page} fig. {figure}, find the possible revisions; don't pick one for me.",
                        )
                    ),
                    Call(
                        "revisions", page="{page}", figure="{figure}", letter="{letter}"
                    ),
                    Assistant(
                        (
                            "No binding saved. Which revision did you mean: {result.revisions}?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
