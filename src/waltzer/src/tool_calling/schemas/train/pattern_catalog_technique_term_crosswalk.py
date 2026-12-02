"""Translate colliding crochet abbreviations into US terms without rewriting copy."""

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

_US_TERMS = {
    "US": {"dc": "double crochet", "tr": "treble crochet"},
    "UK": {"dc": "single crochet", "tr": "double crochet"},
}
_KEY = {
    "US": "yarn over once before inserting hook",
    "UK": "insert hook without a yarn over",
}
_BY_DEFINITION = {definition: style for style, definition in _KEY.items()}


def _convention(declaration, definition):
    known = {
        style
        for style in (declaration, _BY_DEFINITION.get(definition))
        if style is not None
    }
    return next(iter(known)) if len(known) == 1 else None


def _catalog():
    rng = Random(69183)
    numbers = iter(rng.sample(range(0x10000, 0xFFFFF), 420 * 3))
    for index in range(420):
        entry, draft, receipt = (f"{next(numbers):x}" for _ in range(3))
        style = rng.choice(("US", "UK"))
        other = "US" if style == "UK" else "UK"
        term = rng.choice(("dc", "tr"))
        amount = rng.randint(2, 18)
        line = rng.choice(
            (
                f"Work {amount} {term}.",
                f"Repeat {term} {amount} times.",
                f"{amount} {term}, turn.",
            )
        )
        declaration, definition = (
            (style, None),
            (None, _KEY[style]),
            (style, _KEY[style]),
            (style, _KEY[other]),
            (None, None),
            (None, "see illustration (missing)"),
            (style, "see illustration (missing)"),
        )[index % 7]
        # Index values come from a separate import, which can use the wrong style or lose punctuation.
        imported_line, imported_style = line, style
        error = rng.randrange(7)
        if error == 0:
            imported_style = other
        elif error == 1:
            imported_line = line.removesuffix(".")
        imported = f"{imported_line} => {_US_TERMS[imported_style][term]}"
        yield entry, (line, term, declaration, definition, draft, receipt, imported)


_ENTRIES = dict(_catalog())
_ELIGIBLE = tuple(entry for entry, row in _ENTRIES.items() if _convention(*row[2:4]))
_DRAFTS = {_ENTRIES[entry][4]: _ENTRIES[entry][5] for entry in _ELIGIBLE}
_INDEX = {_ENTRIES[entry][5]: _ENTRIES[entry][6] for entry in _ELIGIBLE}


def _line(entry):
    return {"verbatim": _ENTRIES[entry][0]}


def _evidence(entry):
    _, _, declaration, definition, *_ = _ENTRIES[entry]
    return {
        "sources": f"Edition notice: {declaration or 'no declaration'}. Stitch key for dc: {definition or 'not found'}."
    }


def _preview(entry):
    line, term, declaration, definition, draft, *_ = _ENTRIES[entry]
    sources = _evidence(entry)["sources"]
    style = _convention(declaration, definition)
    if style is None:
        reason = (
            "Sources disagree"
            if declaration and definition in _BY_DEFINITION
            else "Convention unproved"
        )
        return {"text": line, "sources": sources, "finding": reason}
    return {
        "draft": draft,
        "text": f"{line} => {_US_TERMS[style][term]}",
        "sources": sources,
        "finding": f"{style} source; US {term if style == 'US' else {'dc': 'sc', 'tr': 'dc'}[term]}",
    }


def _save(draft):
    return {"receipt": _DRAFTS[draft]}


def _verify(receipt, expected):
    observed = _INDEX[receipt]
    return {
        "finding": (
            f"Index matches both fields: {observed}"
            if observed == expected
            else f"Index differs; it has {observed}"
        )
    }


def _cases(rng, count, *, mode="all"):
    entries = tuple(
        entry
        for entry in _ENTRIES
        if mode == "all" or (entry in _ELIGIBLE) == (mode in ("write", "audit"))
    )
    for entry in rng.sample(entries, count):
        case = {"entry": entry}
        if mode == "audit":
            case.update(receipt=_ENTRIES[entry][5], expected=_preview(entry)["text"])
        yield case


_NORMALIZE = User(
    (
        "For {entry}, add a US stitch gloss only if the source convention is established. Preserve the line verbatim and verify both fields.",
        "Add a separate US-term annotation to {entry} if the crochet evidence supports it. Keep the original wording and check the index.",
        "If the crochet dialect is clear for {entry}, file the US equivalent alongside the untouched wording, then verify the saved annotation.",
    )
)
_ENTRY = Parameter(("entry", "crochet_entry"))
_DRAFT = Parameter(("draft", "annotation_draft"))
_RECEIPT = Parameter(("receipt", "annotation_ref"))
_EXPECTED = Parameter(("expected", "expected_annotation"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("line", _line),
        ("evidence", _evidence),
        ("preview", _preview),
        ("save", _save),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "pattern_catalog_technique_term_crosswalk",
    (
        Tool(
            "line",
            ("read_crochet_copy", "get_printed_stitch_line"),
            (
                "Read the exact printed stitch line.",
                "Transcribe without term conversion.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "evidence",
            ("inspect_crochet_convention", "read_dialect_sources"),
            (
                "Read the edition notice and stitch key evidence.",
                "Show source declarations and definitions without translating.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "preview",
            ("preview_us_gloss", "qualify_stitch_annotation"),
            (
                "Draft verbatim copy plus US gloss when convention is evidenced.",
                "Evaluate convention and preview a separate US annotation.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "save",
            ("file_stitch_annotation", "register_crochet_gloss"),
            (
                "Save an authorized annotation draft separately from the printed copy.",
                "Register a supported US gloss draft; return its receipt.",
            ),
            (_DRAFT,),
        ),
        Tool(
            "verify",
            ("verify_stitch_index", "read_back_crochet_annotation"),
            (
                "Compare indexed verbatim and US fields against the expected annotation.",
                "Check the receipt for exact source wording and US gloss.",
            ),
            (_RECEIPT, _EXPECTED),
        ),
    ),
    (
        Task(
            "verbatim_copy",
            (
                (
                    User(
                        (
                            "Transcribe the stitch line on {entry} exactly as printed.",
                            "Give me the wording from {entry}, no term conversion.",
                            "Read the literal stitch line for {entry}; keep the punctuation.",
                        )
                    ),
                    Call("line", entry="{entry}"),
                    Assistant(("{result.verbatim}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "dialect_sources",
            (
                (
                    User(
                        (
                            "What did the edition notice and stitch key say for {entry}? Don't translate yet.",
                            "Check {entry} for original evidence of UK or US terminology.",
                            "Show me the dialect sources on {entry}, including any missing evidence.",
                        )
                    ),
                    Call("evidence", entry="{entry}"),
                    Assistant(("{result.sources}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "gloss_preview",
            (
                (
                    User(
                        (
                            "If the convention is supported, preview the US gloss for {entry}. No write.",
                            "Check whether {entry} can be annotated with US crochet terms. Draft only.",
                            "Can you preview a separate US annotation for {entry} without filing it?",
                        )
                    ),
                    Call("preview", entry="{entry}"),
                    Assistant(
                        (
                            "{result.sources} {result.text} ({result.finding}). Not saved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_gloss",
            (
                (
                    _NORMALIZE,
                    Call("preview", entry="{entry}", save_as="proposal"),
                    Call("save", draft="{proposal.draft}", save_as="saved"),
                    Call(
                        "verify", receipt="{saved.receipt}", expected="{proposal.text}"
                    ),
                    Assistant(("Receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task(
            "decline_gloss",
            (
                (
                    _NORMALIZE,
                    Call("preview", entry="{entry}"),
                    Assistant(
                        (
                            "{result.sources} {result.finding}; no annotation filed. Verbatim: {result.text}",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="hold"),
        ),
        Task(
            "gloss_readback",
            (
                (
                    User(
                        (
                            "Verify {receipt} against this exact annotation: {expected}",
                            "Check the indexed wording and US term under {receipt}; expect {expected}",
                            "Does receipt {receipt} match both parts of {expected}? No edits.",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
