"""Annotate the facsimile sidecar, never the source page or its raster."""

from dataclasses import dataclass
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


_BLANK = "original blank"
_ARTIFACT = "scan artifact"
_MISSING = "missing scan"
_LABELS = (_BLANK, _ARTIFACT, _MISSING)


@dataclass(frozen=True)
class Page:
    copy: str
    position: str
    paper: str
    capture: str
    draft: str
    receipt: str


def _diagnosis(paper, capture):
    if capture == "no exposure attempted" and paper != "not examined":
        return _MISSING
    if capture == "full-page white raster":
        if paper.startswith("verified unmarked"):
            return _BLANK
        if paper.startswith("seen: "):
            return _ARTIFACT
    return None


def _registers():
    rng = Random(89477)
    pages, public = {}, {}
    for section, page in product(range(1, 26), range(1, 9)):
        position = f"G{section}.{page}"
        seen = rng.choice(
            (
                "seen: printed text",
                "seen: ruled lines",
                "seen: music staves",
                "seen: woodcut",
            )
        )
        blank = rng.choice(
            (
                "verified unmarked under raking light",
                "verified unmarked under diffuse light",
            )
        )
        white = "full-page white raster"
        source_observations = (
            (blank, white),
            (seen, white),
            (rng.choice((seen, blank)), "no exposure attempted"),
        )
        observations = [
            (paper, capture, visible)
            for (paper, capture), visible in product(
                source_observations, (*_LABELS, "unclassified")
            )
        ]
        observations.append(
            rng.choice(
                (
                    ("not examined", white, "unclassified"),
                    (seen, "no file; ingest unresolved", "unclassified"),
                    (blank, "no file; ingest unresolved", "unclassified"),
                )
            )
        )
        rng.shuffle(observations)
        for paper, capture, visible in observations:
            copy, receipt = (f"{rng.getrandbits(48):012x}" for _ in range(2))
            draft = rng.choice((*_LABELS, "unclassified"))
            pages[copy, position] = Page(copy, position, paper, capture, draft, receipt)
            # Independent editorial export; it need not yet index the workroom's write.
            public[receipt] = visible
    return pages, public


_PAGES, _PUBLIC = _registers()


def _paper(copy, page):
    return {"surface": _PAGES[copy, page].paper}


def _capture(copy, page):
    return {"capture": _PAGES[copy, page].capture}


def _draft(copy, page):
    return {"note": _PAGES[copy, page].draft}


def _annotate(copy, page, note):
    row = _PAGES[copy, page]
    if note != _diagnosis(row.paper, row.capture):
        return {"status": "rejected"}
    return {"note": note, "receipt": row.receipt}


def _public(receipt):
    return {"note": _PUBLIC[receipt]}


def _cases(rng, count, *, route=None):
    by_position = {}
    for row in _PAGES.values():
        note = _diagnosis(row.paper, row.capture)
        branch = (note, note == _PUBLIC[row.receipt])
        if route is None or route == branch:
            by_position.setdefault(row.position, []).append(row)
    for position in rng.sample(list(by_position), count):
        yield {"copy": rng.choice(by_position[position]).copy, "page": position}


_COPY = Parameter(("copy", "original_copy"))
_PAGE = Parameter(("page", "page_position"))
_PAPER = Call("paper", copy="{copy}", page="{page}", save_as="paper")
_CAPTURE = Call("capture", copy="{copy}", page="{page}", save_as="capture")
_DRAFT = Call("draft", copy="{copy}", page="{page}", save_as="draft")
_REVIEW = User(
    (
        "Classify {page} of {copy} as original blank, scan artifact, or missing scan. If supported, write only a sidecar note and check the public annotation.",
        "For copy {copy}, page {page}, distinguish a genuine blank, a bad capture, and a missing scan. If settled, annotate the sidecar only and verify its public copy.",
        "Is {page} in {copy} originally blank, a scanning artifact, or unscanned? Note a supported finding in the sidecar and check it publicly; don't touch the source.",
    )
)
_REASON = {
    _BLANK: "The verified unmarked paper and full-page white raster agree.",
    _ARTIFACT: "The physical inspection found content that the white raster lost.",
    _MISSING: "The source was examined, but the camera log confirms no exposure.",
}


def _review(note, verified):
    if note is None:
        return Task(
            "indeterminate",
            (
                (
                    _REVIEW,
                    _PAPER,
                    _CAPTURE,
                    Assistant(
                        (
                            "The records don't settle the cause: paper {paper.surface}; scan {capture.capture}. I left the sidecar and source unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=(None, False)),
        )
    ending = (
        "I added {write.note} to the sidecar and confirmed it publicly."
        if verified
        else "I wrote {write.note}, but the public sidecar says {public.note}. The annotation isn't verified."
    )
    return Task(
        note.replace(" ", "_") + ("_verified" if verified else "_delivery_mismatch"),
        (
            (
                _REVIEW,
                _PAPER,
                _CAPTURE,
                Call(
                    "annotate", copy="{copy}", page="{page}", note=note, save_as="write"
                ),
                Call("public", receipt="{write.receipt}", save_as="public"),
                Assistant((f"{_REASON[note]} {ending}",)),
            ),
        ),
        partial(_cases, route=(note, verified)),
    )


SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("paper", _paper),
        ("capture", _capture),
        ("draft", _draft),
        ("annotate", _annotate),
        ("public", _public),
    )
}

SCHEMA = Schema(
    "facsimile_blank_page_intent_annotation",
    (
        Tool(
            "paper",
            ("read_surface_note", "inspect_original_page_record"),
            (
                "Read the physical page inspection.",
                "Look up what was visible on the original paper.",
            ),
            (_COPY, _PAGE),
        ),
        Tool(
            "capture",
            ("read_capture_log", "inspect_page_raster_record"),
            (
                "Read camera and raster observations.",
                "Look up capture evidence for this page.",
            ),
            (_COPY, _PAGE),
        ),
        Tool(
            "draft",
            ("read_sidecar_draft", "working_page_note"),
            (
                "Read the workroom's current annotation.",
                "Open the draft sidecar note, without editing.",
            ),
            (_COPY, _PAGE),
        ),
        Tool(
            "annotate",
            ("set_sidecar_note", "annotate_facsimile_page"),
            (
                "Set sidecar note: original blank, scan artifact, or missing scan.",
                "Label only the sidecar as original blank, scan artifact, or missing scan.",
            ),
            (_COPY, _PAGE, Parameter(("note", "page_label"))),
        ),
        Tool(
            "public",
            ("read_public_sidecar", "verify_indexed_annotation"),
            (
                "Read the public annotation independently by receipt.",
                "Read the exported note for an annotation receipt.",
            ),
            (Parameter(("receipt", "annotation_receipt")),),
        ),
    ),
    (
        Task(
            "surface_read",
            (
                (
                    User(
                        (
                            "Read the paper inspection of {page} in {copy}.",
                            "What did the examiner actually see on {page} of {copy}?",
                            "Look up the original surface evidence for copy {copy}, page {page}.",
                        )
                    ),
                    _PAPER,
                    Assistant(("The recorded surface finding is {paper.surface}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "capture_read",
            (
                (
                    User(
                        (
                            "Get the camera log for {page} in {copy}.",
                            "What raster or capture evidence is logged for copy {copy}, page {page}?",
                            "Read the scanning record for {page} of {copy}.",
                        )
                    ),
                    _CAPTURE,
                    Assistant(("Capture log: {capture.capture}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "draft_read",
            (
                (
                    User(
                        (
                            "Show the workroom sidecar for {page} of {copy}.",
                            "What note is already drafted for copy {copy}, page {page}?",
                            "Read, don't change, the draft annotation on {page} in {copy}.",
                        )
                    ),
                    _DRAFT,
                    Assistant(("The draft annotation is {draft.note}.",)),
                ),
            ),
            _cases,
        ),
        _review(None, False),
        *(_review(note, verified) for note in _LABELS for verified in (True, False)),
    ),
    offer_all_tools=True,
)
