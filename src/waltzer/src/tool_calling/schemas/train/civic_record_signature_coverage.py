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
    rng = Random(75317)
    modes = [
        "declared",
        "both_copies",
        "later_unscanned",
        "no_scan",
        "earlier_copy",
        "later_only",
        "reference_scanned",
        "reference_unscanned",
        "unlisted",
    ] * 120
    numbers = rng.sample(range(1000, 10000), len(modes))
    rng.shuffle(modes)
    covers, scans, accessions, focus = {}, {}, {}, {}
    for number, mode in zip(numbers, modes, strict=True):
        package = f"PK-{number}"
        page, signed_page, cited_page = map(str, rng.sample(range(2, 20), 3))
        earlier, declared, later = (
            f"r{n}" for n in sorted(rng.sample(range(1, 10), 3))
        )
        other_revision = f"r{rng.randrange(1, 10)}"
        included = {signed_page: other_revision}
        references = (cited_page,)
        copies = {signed_page: (other_revision,)}
        register = {}
        if mode.startswith("reference"):
            references += (page,)
        elif mode != "unlisted":
            included[page] = declared

        if mode in ("declared", "both_copies", "later_unscanned"):
            copies[page] = (declared, later) if mode == "both_copies" else (declared,)
        elif mode == "earlier_copy":
            copies[page] = (earlier,)
        elif mode in ("later_only", "reference_scanned") or (
            mode == "unlisted" and rng.choice((False, True))
        ):
            copies[page] = (later,)
        if mode in ("both_copies", "later_unscanned", "later_only") or (
            mode in ("reference_scanned", "reference_unscanned", "unlisted")
            and rng.choice((False, True))
        ):
            register[page] = later

        covers[package] = (included, references)
        scans[package] = copies
        accessions[package] = register
        focus[package] = page
    return covers, scans, accessions, focus


COVERS, SCANS, ACCESSIONS, _FOCUS = _fixtures()


def _cover(package, page):
    included, references = COVERS[package]
    if page in included:
        return f"The cover declares page {page}, {included[page]}, in scope."
    if page in references:
        return f"The cover cites page {page} by reference only."
    return f"The cover neither includes nor cites page {page}."


def _scan(package, page):
    copies = SCANS[package].get(page, ())
    return f"Scan copies for page {page}: {', '.join(copies) or 'none'}."


def _accession(package, page):
    revision = ACCESSIONS[package].get(page)
    if revision:
        return f"The post-issue register lists page {page}, {revision}, as a later attachment."
    return f"No later attachment is logged for page {page}."


def _audit(package, page):
    expected = COVERS[package][0].get(page)
    copies = SCANS[package].get(page, ())
    accession = ACCESSIONS[package].get(page)
    evidence = f"{_cover(package, page)} {_scan(package, page)}"
    if accession:
        evidence += f" Later attachment {accession} is {'in this scan' if accession in copies else 'not in this scan'}."
    if expected is None:
        return {"evidence": evidence, "finding": "No declared inclusion for this page."}
    if expected not in copies:
        return {
            "evidence": evidence,
            "finding": "The declared copy is missing from this scan.",
            "missing_revision": expected,
        }
    return {
        "evidence": evidence,
        "finding": f"The scan includes the declared {expected} copy.",
    }


def _note(package, page, revision):
    if _audit(package, page).get("missing_revision") != revision:
        return "No discrepancy filed: that revision is not a missing declared copy."
    return f"Filed a local scan discrepancy for {package} page {page}, expected {revision}."


def _cases(rng, count, gap=None):
    options = [
        (package, page)
        for package, page in _FOCUS.items()
        if gap is None or ("missing_revision" in _audit(package, page)) == gap
    ]
    for package, page in rng.sample(options, count):
        yield {"package": package, "page": page}


PACKAGE = Parameter(("package", "bundle_id"))
PAGE = Parameter(("page", "leaf_label"))
REVISION = Parameter(("revision", "declared_copy"))
AUDIT = Call("audit", save_as="comparison", package="{package}", page="{page}")
NOTE_IF_GAP = User(
    (
        "Compare page {page} of {package} with the signed cover. File a local scan discrepancy only if the cover includes a copy the scan lacks.",
        "For {package}, page {page}, log a gap only if the revision declared in scope is absent from the scan. Tell me what you found either way.",
        "Reconcile the cover and scan for {package} page {page}. Add a discrepancy if the declared copy is missing, not just because there's a later attachment.",
    )
)

SCHEMA = Schema(
    id="civic_record_signature_coverage",
    tools=(
        Tool(
            "cover",
            ("read_signed_cover_scope", "lookup_cover_declaration"),
            (
                "Read whether a page is included, reference-only, or unlisted on the cover.",
                "Read the cover's page and revision declaration, not signature validity.",
            ),
            (PACKAGE, PAGE),
        ),
        Tool(
            "scan",
            ("read_scan_copy_index", "list_scanned_revisions"),
            (
                "List scanned revisions for one page label.",
                "Read observed scan copies, not declared signature scope.",
            ),
            (PACKAGE, PAGE),
        ),
        Tool(
            "accession",
            ("read_later_attachment_log", "lookup_supplement_accession"),
            (
                "Look up the revision logged as a post-issue attachment.",
                "Read the later accession record for a page label.",
            ),
            (PACKAGE, PAGE),
        ),
        Tool(
            "audit",
            ("reconcile_page_coverage", "compare_cover_to_scan"),
            (
                "Compare cover scope to observed copies and later accessions.",
                "Check for matching declared revisions and distinguish later attachments.",
            ),
            (PACKAGE, PAGE),
        ),
        Tool(
            "note",
            ("file_scan_discrepancy", "log_missing_declared_copy"),
            (
                "Record a local gap for a declared copy missing from the scan.",
                "Add a scan discrepancy for the given expected page revision.",
            ),
            (PACKAGE, PAGE, REVISION),
        ),
    ),
    tasks=(
        Task(
            "read_cover",
            (
                (
                    User(
                        (
                            "How does the signed cover for {package} list page {page}?",
                            "Read the cover entry for {package} page {page}; don't inspect the scan.",
                            "Does {package}'s cover declare page {page} in scope or only cite it?",
                        )
                    ),
                    Call("cover", package="{package}", page="{page}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_scan",
            (
                (
                    User(
                        (
                            "Which revisions of page {page} were scanned for {package}?",
                            "For {package}, show me the scan inventory entry for page {page}.",
                            "Look only at the observed copies of {package} page {page}. What was scanned?",
                        )
                    ),
                    Call("scan", package="{package}", page="{page}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_accession",
            (
                (
                    User(
                        (
                            "Was page {page} of {package} entered as a later attachment?",
                            "Check the post-issue accession log for {package}, page {page}.",
                            "Look up any later supplement logged as page {page} for {package}.",
                        )
                    ),
                    Call("accession", package="{package}", page="{page}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_coverage",
            (
                (
                    User(
                        (
                            "For {package} page {page}, compare the cover to what was scanned; distinguish any later copy.",
                            "Do the scanned copies of page {page} support the cover declaration for {package}?",
                            "Reconcile the declared and observed coverage of {package} page {page}, without filing anything.",
                        )
                    ),
                    AUDIT,
                    Assistant(("{comparison.evidence} {comparison.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_confirmed_gap",
            (
                (
                    NOTE_IF_GAP,
                    AUDIT,
                    Call(
                        "note",
                        package="{package}",
                        page="{page}",
                        revision="{comparison.missing_revision}",
                    ),
                    Assistant(("{comparison.evidence} {comparison.finding} {result}",)),
                ),
            ),
            partial(_cases, gap=True),
        ),
        Task(
            "leave_unflagged",
            (
                (
                    NOTE_IF_GAP,
                    AUDIT,
                    Assistant(
                        (
                            "{comparison.evidence} {comparison.finding} No scan discrepancy was filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, gap=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "cover": (direct_case, _cover),
    "scan": (direct_case, _scan),
    "accession": (direct_case, _accession),
    "audit": (direct_case, _audit),
    "note": (direct_case, _note),
}
