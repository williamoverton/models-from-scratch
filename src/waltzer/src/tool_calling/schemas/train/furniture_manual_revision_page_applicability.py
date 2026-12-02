"""Resolve whether one cited furniture manual page covers one package."""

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


_MODELS = (
    "Alder bench",
    "Bay stool",
    "Cove cabinet",
    "Dune shelf",
    "Elm console",
    "Finch desk",
    "Glen rack",
    "Heath table",
)
_TOPICS = (
    "parts index",
    "panel identification",
    "finish key",
    "package inventory",
    "drawing legend",
)


def _fixtures():
    """Create opaque records for the package, page index and deposited scans."""
    rng = Random(63951)
    design = list(
        product(
            range(len(_MODELS)),
            range(8),
            range(4, 12),
            ("exact", "edition", "model", "insert"),
            ("agrees", "conflicts"),
        )
    )
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(design) * 4))
    packages, labels, scans, abstracts, cases = {}, {}, {}, {}, []
    for model, edition, page, difference, audit in design:
        package, leaf, scan, abstract = (f"{next(refs):06X}" for _ in range(4))
        model_name = _MODELS[model]
        insert = rng.choice(("main", "wide", "compact"))
        package_scope = model_name, edition + 2, insert
        page_scope = (
            rng.choice(tuple(name for name in _MODELS if name != model_name))
            if difference == "model"
            else model_name,
            edition + 2 + rng.choice((-1, 1))
            if difference == "edition"
            else edition + 2,
            rng.choice(
                tuple(name for name in ("main", "wide", "compact") if name != insert)
            )
            if difference == "insert"
            else insert,
        )
        packages[package] = package_scope
        labels[leaf] = page, page_scope, scan
        scanned_page = page + rng.choice((-1, 1)) if audit == "conflicts" else page
        scans[scan] = scanned_page, page_scope, abstract
        abstracts[abstract] = rng.choice(_TOPICS)
        cases.append(
            (
                {"package": package, "leaf": leaf},
                difference == "exact",
                audit == "agrees",
            )
        )
    return packages, labels, scans, abstracts, cases


_PACKAGES, _LABELS, _SCANS, _ABSTRACTS, _FIXTURES = _fixtures()


def _scope(values):
    """Format a model, edition and insert as one compact label."""
    model, edition, insert = values
    return f"{model}, ed. {edition}, {insert} insert"


def _package(package):
    """Read the package's printed document scope."""
    return {"scope": _scope(_PACKAGES[package])}


def _label(leaf):
    """Read a cited page's catalog label without choosing a package."""
    number, scope, _ = _LABELS[leaf]
    return {"label": f"p. {number}: {_scope(scope)}"}


def _preview(package, leaf):
    """Compare the exact kit and page index records."""
    _, scope, scan = _LABELS[leaf]
    kit = _PACKAGES[package]
    return {
        "kit": _scope(kit),
        **_label(leaf),
        "match": kit == scope,
        **({"scan": scan} if kit == scope else {}),
    }


def _imprint(scan):
    """Read the independently cataloged page number and scope from the scan."""
    number, scope, abstract = _SCANS[scan]
    return {"printed": f"p. {number}: {_scope(scope)}", "abstract": abstract}


def _abstract(abstract):
    """Read the verified page's non-procedural subject heading."""
    return {"heading": _ABSTRACTS[abstract]}


def _cases(rng, count, *, eligible=None, agrees=None):
    """Sample unique package/page citations with the requested evidence branch."""
    return rng.sample(
        [
            fields
            for fields, match, audit in _FIXTURES
            if (eligible is None or match == eligible)
            and (agrees is None or audit == agrees)
        ],
        count,
    )


def _task(task_id, request, reply, *calls, **criteria):
    """Bind one evidence path to its prompt pool."""
    return Task(
        task_id, ((request, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_PACKAGE = Parameter(("package", "box_ref"))
_LEAF = Parameter(("leaf", "page_ref"))
_PREVIEW = Call("preview", save_as="index", package="{package}", leaf="{leaf}")
_IMPRINT = Call("imprint", save_as="scan", scan="{index.scan}")
_TOPIC = User(
    (
        "For box {package}, give the subject heading of cited page {leaf} only if its index and scan both confirm it applies.",
        "Look up {leaf} for {package}. Open its heading only after checking that the applicable page label agrees with the printed scan.",
        "I need the topic, not steps: check {leaf} against package {package}, then read its heading only if the scan confirms the index.",
    )
)
_PREVIEW_ONLY = User(
    (
        "Does the indexed page {leaf} cover box {package}? Preview the match; don't open a scan.",
        "Compare {package} with the page index for {leaf}; I only need index applicability.",
        "Using the catalog alone, tell me whether {leaf} is for {package}.",
    )
)

SCHEMA = Schema(
    "furniture_manual_revision_page_applicability",
    (
        Tool(
            "package",
            ("read_package_label", "lookup_box_manual_scope"),
            (
                "Read a box's model, edition and insert.",
                "Recover the manual scope printed on a kit.",
            ),
            (_PACKAGE,),
        ),
        Tool(
            "label",
            ("read_leaf_label", "lookup_indexed_page"),
            (
                "Read a page's catalog label.",
                "Get the indexed page number and scope for a citation.",
            ),
            (_LEAF,),
        ),
        Tool(
            "preview",
            ("preview_page_applicability", "compare_box_and_leaf"),
            (
                "Check exact box/page scope in the index; matches carry a scan reference.",
                "Compare a box label against one cited page without opening its scan.",
            ),
            (_PACKAGE, _LEAF),
        ),
        Tool(
            "imprint",
            ("read_deposit_imprint", "inspect_scanned_page_label"),
            (
                "Read a deposited scan's printed label and heading reference.",
                "Retrieve the independent page imprint for a scan reference.",
            ),
            (Parameter(("scan", "deposit_ref")),),
        ),
        Tool(
            "abstract",
            ("read_page_heading", "lookup_leaf_subject"),
            (
                "Open the page's subject heading only, never its steps.",
                "Read a topic heading by its reference from the scan.",
            ),
            (Parameter(("abstract", "heading_ref")),),
        ),
    ),
    (
        _task(
            "package_label",
            User(
                (
                    "What model, edition and insert are recorded for {package}?",
                    "I have box {package} but no page citation. Read the document label.",
                    "Read the manual identification on kit {package}, without choosing a page.",
                )
            ),
            "Box label: {result.scope}.",
            Call("package", package="{package}"),
        ),
        _task(
            "page_label",
            User(
                (
                    "Read the catalog label for {leaf}; I haven't identified the box.",
                    "What page and scope does citation {leaf} claim?",
                    "Give me the indexed label on page reference {leaf} only.",
                )
            ),
            "Indexed label: {result.label}.",
            Call("label", leaf="{leaf}"),
        ),
        _task(
            "preview_eligible",
            _PREVIEW_ONLY,
            "Index match: {index.label} covers {index.kit}. No scan opened.",
            _PREVIEW,
            eligible=True,
        ),
        _task(
            "preview_ineligible",
            _PREVIEW_ONLY,
            "Index mismatch: {index.label} does not cover {index.kit}. No scan opened.",
            _PREVIEW,
            eligible=False,
        ),
        _task(
            "topic_confirmed",
            _TOPIC,
            "The scan confirms {scan.printed}. Subject: {result.heading}.",
            _PREVIEW,
            _IMPRINT,
            Call("abstract", abstract="{scan.abstract}"),
            eligible=True,
            agrees=True,
        ),
        _task(
            "topic_wrong_scope",
            _TOPIC,
            "{index.label} does not cover {index.kit}. I did not open the heading.",
            _PREVIEW,
            eligible=False,
        ),
        _task(
            "topic_scan_conflict",
            _TOPIC,
            "Index: {index.label}. Deposit: {scan.printed}. The page numbers disagree, so I did not open the heading.",
            _PREVIEW,
            _IMPRINT,
            eligible=True,
            agrees=False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("package", _package),
        ("label", _label),
        ("preview", _preview),
        ("imprint", _imprint),
        ("abstract", _abstract),
    )
}
