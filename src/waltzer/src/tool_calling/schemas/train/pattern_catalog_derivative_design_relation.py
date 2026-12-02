"""Register directed design provenance without merging same-title documents."""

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

_METHODS = {"redraw": "new tracing", "reprint": "same printing plate"}
_CREDIT = {"redraw": "Redrawn after", "reprint": "Reprinted from"}


def _catalog():
    rng = Random(68501)
    size = 700
    numbers = iter(rng.sample(range(0x10000, 0xFFFFF), size * 5))
    for index in range(size):
        document, original, other, draft, receipt = (
            f"{next(numbers):x}" for _ in range(5)
        )
        title = rng.choice(
            ("Juniper Star", "Poppy Windows", "Moss Crown", "Winter Fold", "Aster Walk")
        )
        designer, second = rng.sample(
            ("Eda Pine", "Rin Vo", "Ann Moss", "Ira Keen", "Nia Cobb"), 2
        )
        kind = rng.choice(tuple(_METHODS))
        alternate = "redraw" if kind == "reprint" else "reprint"
        citation, credited, method, source = kind, designer, _METHODS[kind], original
        mode = index % 7
        if mode == 2:
            citation, credited, method, source = None, None, "independent draft", None
        elif mode == 3:
            source = None
        elif mode == 4:
            credited = second
        elif mode == 5:
            method = _METHODS[alternate]
        elif mode == 6:
            citation, credited = None, None
        candidates = [
            (original, designer),
            (other, designer if mode != 4 and rng.randrange(2) else second),
        ]
        rng.shuffle(candidates)
        yield (
            document,
            (
                title,
                citation,
                credited,
                method,
                source,
                tuple(candidates),
                draft,
                receipt,
            ),
        )


_DOCUMENTS = dict(_catalog())


def _credit_text(kind, credited):
    return f"{_CREDIT[kind]} {credited}" if kind else "No source credit"


def _credit(document):
    title, kind, credited, *_ = _DOCUMENTS[document]
    return {"title": title, "credit": _credit_text(kind, credited)}


def _production_text(method, source):
    return f"{method}; source ID {source or 'unrecorded'}"


def _documents(document):
    title, _, _, method, source, candidates, *_ = _DOCUMENTS[document]
    return {
        "title": title,
        "production": _production_text(method, source),
        "candidates": ", ".join(f"{ref} ({designer})" for ref, designer in candidates),
    }


def _qualify(document):
    _, kind, credited, method, source, candidates, *_ = _DOCUMENTS[document]
    authors = dict(candidates)
    if method == "independent draft" and not kind:
        return (
            None,
            "The production card documents an independent draft; the title overlap is coincidental.",
        )
    if not kind:
        return None, "The production card has no corroborating printed source credit."
    if source not in authors:
        return (
            None,
            "The card lacks an exact original document ID; the title is not enough.",
        )
    if credited != authors[source]:
        return (
            None,
            f"Source {source} is by {authors[source]}, not credited designer {credited}.",
        )
    if method != _METHODS[kind]:
        return (
            None,
            "The printed credit and production method disagree on relation type.",
        )
    return (
        (document, kind, source),
        f"Source {source} is by {credited}, consistent with the print credit and production card.",
    )


def _label(document, kind, source):
    return f"{document} {kind} of {source}"


def _preview(document):
    relation, finding = _qualify(document)
    _, kind, credited, method, source, _, draft, _ = _DOCUMENTS[document]
    evidence = f"Print: {_credit_text(kind, credited)}. Production: {_production_text(method, source)}."
    if relation is None:
        return {"finding": f"{evidence} {finding}"}
    return {
        "draft": draft,
        "relation": _label(*relation),
        "finding": f"{evidence} {finding}",
    }


def _registers():
    rng = Random(96314)
    for document, row in _DOCUMENTS.items():
        relation, _ = _qualify(document)
        if relation is None:
            continue
        child, kind, source = relation
        # Independent index imports may reverse the edge or use the wrong relation type.
        error = rng.randrange(7)
        if error == 0:
            child, source = source, child
        elif error == 1:
            kind = "redraw" if kind == "reprint" else "reprint"
        yield row[6], row[7], _label(child, kind, source)


_DRAFTS = {}
_INDEX = {}
for _draft, _receipt, _observed in _registers():
    _DRAFTS[_draft] = _receipt
    _INDEX[_receipt] = _observed


def _save(draft):
    return {"receipt": _DRAFTS[draft]}


def _verify(receipt, expected):
    observed = _INDEX[receipt]
    return {
        "finding": f"Confirmed: {observed}."
        if observed == expected
        else f"Mismatch: index has {observed}, expected {expected}."
    }


def _cases(rng, count, *, mode="all"):
    population = tuple(
        document
        for document, row in _DOCUMENTS.items()
        if mode == "all" or (row[6] in _DRAFTS) == (mode in ("write", "audit"))
    )
    for document in rng.sample(population, count):
        case = {"document": document}
        if mode == "audit":
            case.update(
                receipt=_DOCUMENTS[document][7], expected=_preview(document)["relation"]
            )
        yield case


_RELATE = User(
    (
        "If the printed credit and original document ID support a redraw or reprint for {document}, file and verify the directed relation. Never merge records.",
        "For {document}, register and read back a link to its exact source only if credit and production agree on redraw or reprint. Keep both records.",
        "Check whether {document} really derives from an identified original. If the evidence agrees, record and verify the exact relation without merging anything.",
    )
)
_DOCUMENT = Parameter(("document", "pattern_record"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("credit", _credit),
        ("documents", _documents),
        ("preview", _preview),
        ("save", _save),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "pattern_catalog_derivative_design_relation",
    (
        Tool(
            "credit",
            ("read_printed_design_credit", "inspect_pattern_attribution"),
            (
                "Read the exact printed source credit, if any.",
                "Get the document title and its printed attribution.",
            ),
            (_DOCUMENT,),
        ),
        Tool(
            "documents",
            ("read_source_document_refs", "inspect_production_card"),
            (
                "Read production method, source ID and same-title candidates.",
                "List documentary source references and candidate designers.",
            ),
            (_DOCUMENT,),
        ),
        Tool(
            "preview",
            ("preview_design_relation", "qualify_derivative_link"),
            (
                "Check credit and document evidence for a directed relation; do not save.",
                "Draft an exact redraw or reprint link only if supported.",
            ),
            (_DOCUMENT,),
        ),
        Tool(
            "save",
            ("register_derivative_link", "file_design_relation"),
            (
                "Save an authorized relation draft without merging either record.",
                "File the directed provenance edge and return a receipt.",
            ),
            (Parameter(("draft", "relation_draft")),),
        ),
        Tool(
            "verify",
            ("verify_design_relation", "audit_provenance_edge"),
            (
                "Compare indexed source, derivative and relation type to the expected edge.",
                "Verify the relation's exact direction and type by receipt.",
            ),
            (
                Parameter(("receipt", "edge_ref")),
                Parameter(("expected", "expected_edge")),
            ),
        ),
    ),
    (
        Task(
            "printed_credit",
            (
                (
                    User(
                        (
                            "What source credit is printed on {document}? Don't infer links.",
                            "Transcribe the attribution on the {document} leaf, if there is one.",
                            "Read the printed design credit for {document}; no catalog changes.",
                        )
                    ),
                    Call("credit", document="{document}"),
                    Assistant(("{result.title}: {result.credit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_ids",
            (
                (
                    User(
                        (
                            "Read {document}'s production card and list the same-title source IDs.",
                            "Show the production method, cited ID and candidate document IDs for {document}; don't register anything.",
                            "Find the production reference and same-title candidate records for {document}. I only want the evidence.",
                        )
                    ),
                    Call("documents", document="{document}"),
                    Assistant(
                        (
                            "{result.title}: {result.production}. Same-title candidates: {result.candidates}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "relation_preview",
            (
                (
                    User(
                        (
                            "Assess whether {document} is a redraw, reprint or only a title match. Preview, don't save.",
                            "Check the case for a source link on {document}, but make no changes.",
                            "Can {document} be linked to a specific original? Review the evidence without registering.",
                        )
                    ),
                    Call("preview", document="{document}"),
                    Assistant(("{result.finding} Nothing filed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "register_relation",
            (
                (
                    _RELATE,
                    Call("preview", document="{document}", save_as="proposal"),
                    Call("save", draft="{proposal.draft}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        expected="{proposal.relation}",
                    ),
                    Assistant(
                        (
                            "Receipt {saved.receipt}. {result.finding} Both records remain separate.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task(
            "decline_relation",
            (
                (
                    _RELATE,
                    Call("preview", document="{document}"),
                    Assistant(
                        ("{result.finding} No relation filed or records merged.",)
                    ),
                ),
            ),
            partial(_cases, mode="hold"),
        ),
        Task(
            "relation_readback",
            (
                (
                    User(
                        (
                            "Check receipt {receipt} for this exact directed relation: {expected}.",
                            "Verify {expected} at {receipt}; do not change the link.",
                            "Does {receipt} have the exact type and direction in {expected}?",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
