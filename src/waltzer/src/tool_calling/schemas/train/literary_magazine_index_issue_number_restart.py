"""Resolve repeated issue numbers by reading the physical imprint against the catalog."""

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


MASTHEADS = (
    "The Sedge",
    "Ink Ledge",
    "Margin Light",
    "Folio Club",
    "The Fen",
    "Paper Kite",
)
OUTCOMES = ("unique", "ambiguous", "absent")


def _fixtures():
    rng = Random(391057)
    outcomes = list(OUTCOMES) * 240
    rng.shuffle(outcomes)
    scans = {}
    catalog = {}
    numbers = rng.sample(range(10000, 99999), 5 * len(outcomes))
    for i, outcome in enumerate(outcomes):
        scan, audit_entry, *refs = map(str, numbers[5 * i : 5 * i + 5])
        masthead, other = rng.sample(MASTHEADS, 2)
        volume, year = rng.randint(1, 11), rng.randint(1960, 2015)
        imprint = (masthead, volume, year)
        number = str(rng.randint(1, 8))
        near = [
            (other, volume, year),
            (masthead, volume + 1, year),
            (masthead, volume, year - 1),
        ]
        if outcome != "absent":
            near[rng.randrange(len(near))] = imprint
        if outcome == "ambiguous":
            near[
                rng.choice([j for j, value in enumerate(near) if value != imprint])
            ] = imprint
        for ref, candidate in zip(refs, near, strict=True):
            catalog[ref] = (number, candidate)
        other_number = rng.choice([str(n) for n in range(1, 9) if str(n) != number])
        catalog[audit_entry] = (other_number, imprint)
        linked = rng.choice(refs + [None])
        scans[scan] = (number, imprint, tuple(refs), linked, audit_entry)
    return scans, catalog


SCANS, CATALOG = _fixtures()


def _format(imprint):
    masthead, volume, year = imprint
    return f"{masthead}, v{volume}, {year}/{str(year + 1)[-2:]}"


def _read_masthead(scan):
    number, imprint, _, _, _ = SCANS[scan]
    return {"issue": number, "imprint": _format(imprint)}


def _candidates(scan, issue):
    number, _, refs, _, _ = SCANS[scan]
    return {
        "entries": "; ".join(
            f"{ref}: {_format(CATALOG[ref][1])}" for ref in refs if issue == number
        )
    }


def _catalog_entry(entry):
    issue, imprint = CATALOG[entry]
    return {"issue": issue, "imprint": _format(imprint)}


def _current_link(scan):
    return {"entry": SCANS[scan][3] or "none"}


def _stage(scan, entry):
    number, imprint, refs, _, _ = SCANS[scan]
    matches = [ref for ref in refs if CATALOG[ref] == (number, imprint)]
    if matches != [entry]:
        return {"status": "not eligible"}
    return {"proposal": f"scan {scan} → issue entry {entry}"}


def _cases(rng, count, *, outcome=None, agrees=None):
    pool = []
    for scan, (number, imprint, refs, _, audit_entry) in SCANS.items():
        matches = [ref for ref in refs if CATALOG[ref] == (number, imprint)]
        actual = ("absent", "unique", "ambiguous")[len(matches)]
        if outcome is not None and outcome != actual:
            continue
        entries = [ref for ref in refs if agrees is None or (ref in matches) == agrees]
        if agrees is False:
            entries.append(audit_entry)
        if entries:
            pool.append((scan, number, matches, entries))
    for scan, number, matches, entries in rng.sample(pool, count):
        yield {
            "scan": scan,
            "number": number,
            "match": matches[0] if matches else "",
            "entry": rng.choice(entries),
        }


SCAN = Parameter(("scan", "scan_ref"))
ISSUE = Parameter(("issue", "printed_number"))
ENTRY = Parameter(("entry", "catalog_ref"))
TOOLS = (
    Tool(
        "masthead",
        ("read_scan_masthead", "inspect_issue_imprint"),
        (
            "Read the issue number, masthead, volume and school year from the scan.",
            "Transcribe the physical issue imprint, independently of the catalog.",
        ),
        (SCAN,),
    ),
    Tool(
        "candidates",
        ("find_number_restarts", "list_same_number_entries"),
        (
            "List all catalog entries sharing the numbered issue in the scan's collection.",
            "List catalog candidates for the given scan and printed issue number.",
        ),
        (SCAN, ISSUE),
    ),
    Tool(
        "entry",
        ("read_catalog_issue", "lookup_filed_imprint"),
        (
            "Read an exact catalog entry's stored issue imprint.",
            "Retrieve the filed masthead, volume, year and number by catalog reference.",
        ),
        (ENTRY,),
    ),
    Tool(
        "link",
        ("read_scan_assignment", "lookup_current_issue_link"),
        (
            "Read the scan's existing index assignment without verifying it.",
            "Return the issue entry currently linked to the scan.",
        ),
        (SCAN,),
    ),
    Tool(
        "stage",
        ("draft_issue_assignment", "preview_scan_link"),
        (
            "Draft a local scan assignment for a unique exact imprint match.",
            "Preview a link from a scan to its unambiguous catalog entry; don't commit.",
        ),
        (SCAN, ENTRY),
    ),
)

IMPRINT = Call("masthead", save_as="printed", scan="{scan}")
RECONCILE = User(
    (
        "Match scan {scan} by its masthead, volume and school year. Draft a link only for a unique match.",
        "Issue numbers restarted here. Check scan {scan} against the catalog and preview a link only if its imprint matches one entry.",
        "For scan {scan}, confirm the full issue imprint before proposing any link; leave ties unresolved.",
    )
)
VERIFY = User(
    (
        "Does filed entry {entry} agree with the issue number and imprint on scan {scan}? Audit only.",
        "Check scan {scan} against entry {entry}; compare the imprint as well as the number.",
        "Is {entry} consistent with the issue number, masthead, volume and year of scan {scan}? Don't draft a change.",
    )
)


def _reconcile(outcome):
    steps = [
        RECONCILE,
        IMPRINT,
        Call("candidates", scan="{scan}", issue="{printed.issue}"),
    ]
    if outcome == "unique":
        steps.append(Call("stage", save_as="draft", scan="{scan}", entry="{match}"))
    reply = {
        "unique": "Only one full imprint matches. Local draft: {draft.proposal}.",
        "ambiguous": "Multiple entries match {printed.imprint}. The scan remains unresolved; no link was drafted.",
        "absent": "The issue number repeats, but no entry matches {printed.imprint}. No link was drafted.",
    }[outcome]
    return Task(
        f"reconcile_{outcome}",
        ((*steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _verify(agrees):
    reply = (
        "Yes. Both record issue {printed.issue}, {printed.imprint}."
        if agrees
        else "No. The scan records issue {printed.issue}, {printed.imprint}; entry {entry} records issue {filed.issue}, {filed.imprint}."
    )
    return Task(
        f"verify_{'agreement' if agrees else 'disagreement'}",
        (
            (
                VERIFY,
                IMPRINT,
                Call("entry", save_as="filed", entry="{entry}"),
                Assistant((reply,)),
            ),
        ),
        partial(_cases, agrees=agrees),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "literary_magazine_index_issue_number_restart",
    TOOLS,
    (
        *(_reconcile(outcome) for outcome in OUTCOMES),
        _verify(True),
        _verify(False),
        _lookup(
            "masthead",
            (
                "Transcribe the imprint from scan {scan}.",
                "What does the scan {scan} masthead say?",
                "For scan {scan}, give the printed issue number and full imprint, not catalog data.",
            ),
            IMPRINT,
            "Printed issue {printed.issue}: {printed.imprint}.",
        ),
        _lookup(
            "entry",
            (
                "Read the filed imprint for catalog entry {entry}.",
                "Which issue is stored under {entry}?",
                "Give the cataloged number and imprint for entry {entry}.",
            ),
            Call("entry", entry="{entry}"),
            "Filed issue {result.issue}: {result.imprint}.",
        ),
        _lookup(
            "link",
            (
                "Which issue entry is currently linked to scan {scan}?",
                "Read the existing assignment for {scan}; don't verify it.",
                "Show the scan {scan} index pointer as it stands.",
            ),
            Call("link", scan="{scan}"),
            "Current issue link: {result.entry}.",
        ),
        _lookup(
            "candidates",
            (
                "List the catalog entries numbered {number} in scan {scan}'s collection.",
                "Show all no. {number} entries for the collection of scan {scan}, without picking one.",
                "Find the repeated issue {number} candidates for scan {scan}.",
            ),
            Call("candidates", scan="{scan}", issue="{number}"),
            "Candidates: {result.entries}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "masthead": (direct_case, _read_masthead),
    "candidates": (direct_case, _candidates),
    "entry": (direct_case, _catalog_entry),
    "link": (direct_case, _current_link),
    "stage": (direct_case, _stage),
}
