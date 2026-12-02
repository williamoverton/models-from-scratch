"""Classify requested symmetry work from instructions, not from the drawing."""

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


_SHEETS = tuple(f"W{n}" for n in range(12, 122))
_FIGURES = ("I", "II", "III", "IV")
_LABELS = ("reflection only", "rotation only", "reflection and rotation", "neither")
_WORDING = {
    "reflection only": (
        "Check for reflection symmetry.",
        "Look for a mirror line, if one exists.",
    ),
    "rotation only": (
        "Check for rotational symmetry.",
        "Test for a matching turn short of a full turn.",
    ),
    "reflection and rotation": (
        "Investigate reflection and rotation symmetry.",
        "Check for mirror lines and matching turns.",
    ),
    "neither": ("Skip the symmetry check.", "No symmetry analysis for this item."),
}
_rng = Random(91411)
_HEAD_IDS = dict(
    zip(
        _SHEETS,
        (f"h{n:x}" for n in _rng.sample(range(4096, 65536), len(_SHEETS))),
        strict=True,
    )
)
_HEADER = {ref: (sheet, _rng.choice(_LABELS)) for sheet, ref in _HEAD_IDS.items()}
_SCOPES = tuple(product(_SHEETS, _FIGURES))
_NOTE_IDS = dict(
    zip(
        _SCOPES,
        (f"n{n:x}" for n in _rng.sample(range(4096, 65536), len(_SCOPES))),
        strict=True,
    )
)
_NOTES = {}
_PROOF = {}
for (_sheet, _figure), _ref in _NOTE_IDS.items():
    _local = _rng.choice((None, None, None, *_LABELS))
    _NOTES[_ref] = (_sheet, _local)
    _expected = _HEADER[_HEAD_IDS[_sheet]][1] if _local is None else _local
    _proof = (
        _rng.choice(tuple(label for label in _LABELS if label != _expected))
        if _rng.random() < 0.28
        else _expected
    )
    _PROOF[_ref] = (_proof, _rng.choice(_WORDING[_proof]))
_HEADER_LINES = {
    ref: _rng.choice(_WORDING[label]) for ref, (_, label) in _HEADER.items()
}
_NOTE_LINES = {
    ref: f"Replace the worksheet default: {_rng.choice(_WORDING[label])}"
    if label is not None
    else "No figure exception recorded."
    for ref, (_, label) in _NOTES.items()
}


def _header(sheet):
    ref = _HEAD_IDS[sheet]
    return {"ref": ref, "text": _HEADER_LINES[ref]}


def _exception(sheet, figure):
    ref = _NOTE_IDS[sheet, figure]
    return {"ref": ref, "text": _NOTE_LINES[ref]}


def _proof_instruction(sheet, figure):
    return {"text": _PROOF[_NOTE_IDS[sheet, figure]][1]}


def _classify(header_ref, exception_ref):
    header_sheet, default = _HEADER[header_ref]
    local_sheet, local = _NOTES[exception_ref]
    if header_sheet != local_sheet:
        raise ValueError("Header and exception must be from the same worksheet")
    if local is None:
        return {"requested": default, "basis": "worksheet default"}
    return {"requested": local, "basis": "figure exception"}


def _audit(exception_ref, expected):
    actual, _ = _PROOF[exception_ref]
    if actual == expected:
        return {"finding": f"Proof agrees: {actual}."}
    return {"finding": f"Proof asks for {actual}; source calls for {expected}."}


def _cases(rng, count):
    for sheet, figure in rng.choices(_SCOPES, k=count):
        yield dict(sheet=sheet, figure=figure)


_SHEET = Parameter(("sheet", "worksheet"))
_FIGURE = Parameter(("figure", "diagram"))
_HEADER_REF = Parameter(("header_ref", "default_record"))
_EXCEPTION_REF = Parameter(("exception_ref", "figure_note_ref"))
_READ_BOTH = (
    Call("header", save_as="header", sheet="{sheet}"),
    Call("exception", save_as="exception", sheet="{sheet}", figure="{figure}"),
    Call(
        "classify",
        save_as="effective",
        header_ref="{header.ref}",
        exception_ref="{exception.ref}",
    ),
)
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("header", _header),
        ("exception", _exception),
        ("proof", _proof_instruction),
        ("classify", _classify),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "geometry_worksheet_symmetry_claim_evidence",
    (
        Tool(
            "header",
            ("read_symmetry_default", "worksheet_symmetry_header"),
            (
                "Read the worksheet-wide symmetry directive.",
                "Get the default instruction shared by figures.",
            ),
            (_SHEET,),
        ),
        Tool(
            "exception",
            ("read_figure_exception", "lookup_symmetry_override"),
            (
                "Read a figure's instruction exception or its absence.",
                "Get the figure note that can replace the default.",
            ),
            (_SHEET, _FIGURE),
        ),
        Tool(
            "proof",
            ("read_proof_symmetry_text", "printed_figure_instruction"),
            (
                "Read the figure directive actually printed in the proof.",
                "Get the proof text independently of source instructions.",
            ),
            (_SHEET, _FIGURE),
        ),
        Tool(
            "classify",
            ("classify_symmetry_request", "resolve_figure_directive"),
            (
                "Apply a figure exception over the header and classify what is asked.",
                "Resolve the requested symmetry work from two source records.",
            ),
            (_HEADER_REF, _EXCEPTION_REF),
        ),
        Tool(
            "audit",
            ("audit_symmetry_proof", "verify_printed_directive"),
            (
                "Compare the figure's proof against its expected instruction category.",
                "Check proof wording against the source-based classification.",
            ),
            (_EXCEPTION_REF, Parameter(("expected", "expected_category"))),
        ),
    ),
    (
        Task(
            "effective_request",
            (
                (
                    User(
                        (
                            "For {sheet} figure {figure}, what symmetry work is requested after applying any figure exception? Don't solve it.",
                            "Read the global and local instructions for {sheet} fig. {figure}; classify what pupils are asked to check.",
                            "Does {sheet} figure {figure} ask for reflection, rotation, both, or neither? Use the instructions, not the shape.",
                        )
                    ),
                    *_READ_BOTH,
                    Assistant(
                        ("Requested: {effective.requested} ({effective.basis}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_proof",
            (
                (
                    User(
                        (
                            "Audit the printed symmetry directive for {sheet}, figure {figure}, against the header plus any exception. No edits.",
                            "Does the proof for {sheet} figure {figure} ask for the same symmetry work as the source instructions? Report only.",
                            "Read-only proof check: for {sheet} fig. {figure}, compare its printed category with the effective source request.",
                        )
                    ),
                    *_READ_BOTH,
                    Call(
                        "audit",
                        exception_ref="{exception.ref}",
                        expected="{effective.requested}",
                    ),
                    Assistant(("{result.finding} No text changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_default",
            (
                (
                    User(
                        (
                            "Read the worksheet-wide symmetry instruction for {sheet}; ignore the figure notes.",
                            "What's the default direction on symmetry in the {sheet} header?",
                            "Pull the shared symmetry instruction from {sheet}, not any asterisked exceptions.",
                        )
                    ),
                    Call("header", sheet="{sheet}"),
                    Assistant(("Worksheet header: {result.text}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exception",
            (
                (
                    User(
                        (
                            "Is there a symmetry exception on {sheet} figure {figure}? Read only the figure note.",
                            "Look up the local override for {sheet} fig. {figure}; don't substitute the worksheet rule if absent.",
                            "What's noted about changing the symmetry instruction for figure {figure} on {sheet}?",
                        )
                    ),
                    Call("exception", sheet="{sheet}", figure="{figure}"),
                    Assistant(("Figure note: {result.text}",)),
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
                            "Read what the proof actually prints about symmetry for {sheet}, figure {figure}.",
                            "I need the printed instruction only, not the source rule, for {sheet} fig. {figure}.",
                            "Pull the proof's symmetry wording for figure {figure} on {sheet}; don't assess the drawing.",
                        )
                    ),
                    Call("proof", sheet="{sheet}", figure="{figure}"),
                    Assistant(("Proof: {result.text}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
