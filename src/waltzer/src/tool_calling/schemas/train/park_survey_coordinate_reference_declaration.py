"""Compare declared park survey reference labels without interpreting coordinates."""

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

_LABELS = (
    "EPSG:4326",
    "OGC:CRS84",
    "EPSG:26915",
    "EPSG:26918",
    "EPSG:3857",
    "EPSG:27700",
)
_MISSING = "not declared"


def _exports():
    rng = Random(67133)
    strata = [
        (source_state, same_label, wrong_revision, archive_diff)
        for source_state in range(3)
        for same_label in (False, True)
        for wrong_revision in (False, True)
        for archive_diff in (False, True)
        for _ in range(200)
    ]
    rng.shuffle(strata)
    ids = iter(rng.sample(range(0x10000, 0x100000), 5 * len(strata)))
    for state, same, wrong, differs in strata:
        export, declaration, source_revision, alternate, header = (
            f"{next(ids):05X}" for _ in range(5)
        )
        source, other = rng.sample(_LABELS, 2)
        shown = source if same else other
        if state == 1:
            source = _MISSING
        elif state == 2:
            shown = _MISSING
        archive = (
            rng.choice(tuple(label for label in (*_LABELS, _MISSING) if label != shown))
            if differs
            else shown
        )
        yield (
            export,
            (
                header,
                declaration,
                alternate if wrong else source_revision,
                source_revision,
                shown,
                source,
                archive,
            ),
        )


_EXPORTS = dict(_exports())
_HEADERS = {row[0]: export for export, row in _EXPORTS.items()}
_DECLARATIONS = {row[1]: export for export, row in _EXPORTS.items()}


def _header(export):
    header, declaration, revision, _, shown, _, _ = _EXPORTS[export]
    return {
        "header": header,
        "declaration": declaration,
        "rev": revision,
        "label": shown,
    }


def _source(declaration):
    _, _, _, revision, _, label, _ = _EXPORTS[_DECLARATIONS[declaration]]
    return {"rev": revision, "label": label}


def _issue(row):
    _, _, linked, actual, shown, source, _ = row
    reasons = []
    if linked != actual:
        reasons.append("source revision differs")
    if source == _MISSING or shown == _MISSING:
        reasons.append("a label is undeclared")
    elif shown == source:
        reasons.append("labels already match")
    return "; ".join(reasons)


def _preview(export):
    row = _EXPORTS[export]
    issue = _issue(row)
    return (
        {"source": row[5], "export": row[4], "reason": issue}
        if issue
        else {
            "draft": f"Review source {row[5]} vs export {row[4]} on revision {row[3]}"
        }
    )


def _queue(header, declaration):
    export = _HEADERS[header]
    if export != _DECLARATIONS[declaration] or _issue(_EXPORTS[export]):
        return {"status": "refused"}
    return {"status": "queued"}


def _manifest(export):
    return {"label": _EXPORTS[export][-1]}


def _comparison(row):
    _, _, linked, actual, shown, source, _ = row
    if linked != actual:
        return "The header cites a different source revision."
    if source == _MISSING or shown == _MISSING:
        return "There aren't two declared labels to compare."
    return (
        "The declared labels match."
        if source == shown
        else "The declared labels differ."
    )


def _cases(rng, count, *, ready=None, match=None):
    pool = [
        {
            "export": export,
            "declaration": row[1],
            "reason": _issue(row),
            "comparison": _comparison(row),
        }
        for export, row in _EXPORTS.items()
        if (ready is None or ready == (not _issue(row)))
        and (match is None or match == (row[4] == row[6]))
    ]
    return rng.sample(pool, count)


EXPORT = Parameter(("export", "park_layer_export"))
DECLARATION = Parameter(("declaration", "source_crs_ref"))
HEADER = Call("header", export="{export}", save_as="header")
SOURCE = Call("source", declaration="{header.declaration}", save_as="source")
MANIFEST = Call("manifest", export="{export}", save_as="manifest")
EVIDENCE = "Source {source.label} (rev {source.rev}); export {header.label} (claims rev {header.rev}). No coordinate inference or transform."
QUEUE = User(
    (
        "Queue label review for export {export} only if both labels are declared, differ, and refer to the same source revision. Never reproject it.",
        "For {export}, open a local review only for a declared label mismatch on matching source revisions. Do not relabel or transform anything.",
        "Review {export}'s references. File a discrepancy only if it cites the declaration's revision and the explicit labels differ; leave coordinate values alone.",
    )
)
PREVIEW = User(
    (
        "Preview a label discrepancy ticket for {export} if eligible; don't queue it.",
        "Show the draft review for {export}, or explain why no draft is possible. No changes to the export or ticket queue.",
        "Run the CRS label review preview for {export} without filing it or interpreting coordinates.",
    )
)
VERIFY = User(
    (
        "For {export}, verify whether the archived manifest's label matches the export header. No edits.",
        "Did {export} carry the same CRS label in its header and archived manifest? Compare the recorded values only.",
        "Reconcile {export}'s header label with its archived manifest label and tell me if they differ.",
    )
)

SIMULATIONS = {
    "header": (direct_case, _header),
    "source": (direct_case, _source),
    "preview": (direct_case, _preview),
    "queue": (direct_case, _queue),
    "manifest": (direct_case, _manifest),
}

SCHEMA = Schema(
    id="park_survey_coordinate_reference_declaration",
    offer_all_tools=True,
    tools=(
        Tool(
            "header",
            ("read_export_crs_label", "open_layer_header"),
            (
                "Read the label and source reference written in an export header.",
                "Get an export's CRS label and its claimed source revision.",
            ),
            (EXPORT,),
        ),
        Tool(
            "source",
            ("read_source_crs", "open_crs_declaration"),
            (
                "Read the source declaration's reference label and revision.",
                "Fetch CRS metadata from the named source record, not coordinates.",
            ),
            (DECLARATION,),
        ),
        Tool(
            "preview",
            ("preview_label_review", "draft_crs_discrepancy"),
            (
                "Preview an eligible label-review ticket without queuing it.",
                "Return a draft or eligibility reason from export and source metadata.",
            ),
            (EXPORT,),
        ),
        Tool(
            "queue",
            ("queue_label_review", "stage_crs_discrepancy"),
            (
                "Queue local review of unlike declared labels on a common source revision.",
                "File a label discrepancy using header and declaration evidence without transforming anything.",
            ),
            (Parameter(("header", "export_header_ref")), DECLARATION),
        ),
        Tool(
            "manifest",
            ("read_crs_archive", "read_manifest_label"),
            (
                "Read the CRS label in a separately archived manifest.",
                "Fetch the export reference label recorded in the manifest archive.",
            ),
            (EXPORT,),
        ),
    ),
    tasks=(
        Task(
            "compare_declarations",
            (
                (
                    User(
                        (
                            "Compare the export header and source declaration for {export}. Report only recorded labels and revisions.",
                            "What CRS names do the source and export actually declare for {export}? Don't guess from coordinates.",
                            "For {export}, list the header and declaration labels side by side without any reprojection.",
                        )
                    ),
                    HEADER,
                    SOURCE,
                    Assistant((EVIDENCE + " {comparison}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "queue_discrepancy",
            (
                (
                    QUEUE,
                    HEADER,
                    SOURCE,
                    Call(
                        "queue",
                        header="{header.header}",
                        declaration="{header.declaration}",
                    ),
                    Assistant(("Review {result.status}. " + EVIDENCE,)),
                ),
            ),
            partial(_cases, ready=True),
        ),
        Task(
            "do_not_queue",
            (
                (
                    QUEUE,
                    HEADER,
                    SOURCE,
                    Assistant(("Nothing queued: {reason}. " + EVIDENCE,)),
                ),
            ),
            partial(_cases, ready=False),
        ),
        *(
            Task(
                f"preview_{kind}",
                ((PREVIEW, Call("preview", export="{export}"), Assistant((reply,))),),
                partial(_cases, ready=ready),
            )
            for kind, ready, reply in (
                ("draft", True, "Preview only: {result.draft}."),
                (
                    "ineligible",
                    False,
                    "No draft: {result.reason}. Source: {result.source}; export: {result.export}.",
                ),
            )
        ),
        *(
            Task(
                f"manifest_{kind}",
                ((VERIFY, HEADER, MANIFEST, Assistant((reply,))),),
                partial(_cases, match=match),
            )
            for kind, match, reply in (
                (
                    "matches",
                    True,
                    "The header and archived manifest agree: {manifest.label}.",
                ),
                (
                    "differs",
                    False,
                    "The header says {header.label}; the archived manifest says {manifest.label}. They differ.",
                ),
            )
        ),
        Task(
            "source_only",
            (
                (
                    User(
                        (
                            "Read declaration {declaration}: give me its revision and CRS label.",
                            "What label is actually on source declaration {declaration}? Don't consult any export.",
                            "Pull declared reference metadata for {declaration}, not coordinate values.",
                        )
                    ),
                    Call("source", declaration="{declaration}"),
                    Assistant(("Source rev {result.rev}: {result.label}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "manifest_only",
            (
                (
                    User(
                        (
                            "Read the archived manifest label for {export} without checking the header.",
                            "For {export}, what CRS label was filed in the manifest? Just read the archive.",
                            "Pull {export}'s reference label from the manifest archive only.",
                        )
                    ),
                    MANIFEST,
                    Assistant(("The manifest records {manifest.label}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
