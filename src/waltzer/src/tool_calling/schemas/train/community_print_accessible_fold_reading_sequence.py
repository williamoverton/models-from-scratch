"""Use the documented opening route and issued imposition to linearize a foldout."""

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


# A/B are faces on the shop drawing; numbers are slots on that face.
_FOLDS = (
    ("half fold", ("A2", "B1", "B2", "A1")),
    ("left tuck", ("A3", "A1", "B1", "B2", "B3", "A2")),
    ("right tuck", ("A1", "A3", "B3", "B2", "B1", "A2")),
    ("concertina", ("B1", "A1", "A2", "B2", "B3", "A3")),
    ("reversed concertina", ("A3", "B3", "B2", "A2", "A1", "B1")),
)
_HEADINGS = (
    ("Welcome", "Map", "Entrances", "Hours", "Tickets", "Contacts", "Toilets"),
    (
        "Garden tour",
        "Plant list",
        "Rules",
        "Schedule",
        "Volunteers",
        "Quiz",
        "More walks",
    ),
    (
        "Drop-in",
        "Getting here",
        "Services",
        "Interpreters",
        "Bookings",
        "Costs",
        "Help",
    ),
    (
        "Trail guide",
        "Shelters",
        "Grades",
        "Wildlife",
        "Warnings",
        "Route key",
        "Check-in",
    ),
)


def _fixtures():
    rng = Random(71421)
    jobs = rng.sample(range(10000, 99999), 810)
    refs = rng.sample(range(10000, 99999), 2 * len(jobs))
    folds, issue, sheets, bench, drafts, cases = {}, {}, {}, {}, {}, []
    for i, number in enumerate(jobs):
        job = f"J{number}"
        issued, old = f"F{refs[2 * i]}", f"F{refs[2 * i + 1]}"
        method, slots = rng.choice(_FOLDS)
        headings = rng.sample(rng.choice(_HEADINGS), len(slots))
        retired = headings.copy()
        a, b = rng.sample(range(len(slots)), 2)
        if rng.randrange(2):
            retired[a], retired[b] = retired[b], retired[a]
        folds[job] = method, slots
        issue[job] = {"sheet": issued}
        sheets[issued] = dict(zip(slots, headings))
        sheets[old] = dict(zip(slots, retired))
        draft = retired.copy()
        if rng.randrange(2):
            draft.reverse()
        drafts[job] = {"order": _path(draft)}
        mode = rng.randrange(4)
        if mode == 0:
            bench[job] = {"sheet": "none", "order": "none"}
        elif mode == 1:
            bench[job] = {"sheet": old, "order": _path(retired)}
        else:
            measured = headings.copy()
            if mode == 2:
                a, b = rng.sample(range(1, len(slots) - 1), 2)
                measured[a], measured[b] = measured[b], measured[a]
            bench[job] = {"sheet": issued, "order": _path(measured)}
        cases.append(dict(job=job, ref=rng.choice((issued, old))))
    return folds, issue, sheets, bench, drafts, cases


def _path(values):
    return " → ".join(values)


_FOLD, _ISSUE, _SHEETS, _BENCH, _DRAFTS, _CASES = _fixtures()


def _cases(rng, count, *, intent=None):
    for case in rng.sample(_CASES, count):
        if intent is None:
            yield case
            continue
        job = case["job"]
        _, slots = _FOLD[job]
        sheet = _ISSUE[job]["sheet"]
        order = _path(_SHEETS[sheet][slot] for slot in slots)
        observed = _BENCH[job]
        if observed["sheet"] == "none":
            verdict = "No folded sample is on file to verify it."
        elif observed["sheet"] != sheet:
            verdict = f"The folded sample is from {observed['sheet']}, not issued {sheet}; not verified."
        elif observed["order"] != order:
            verdict = f"The folded sample disagrees: {observed['order']}."
        else:
            verdict = "The folded sample from the issued sheet matches."
        yield dict(case, order=order, verdict=verdict)


def _fold(job):
    method, slots = _FOLD[job]
    return {"fold": method, "route": _path(slots)}


def _issue(job):
    return _ISSUE[job]


def _artwork(ref):
    return {
        "panels": "; ".join(
            f"{slot}={heading}" for slot, heading in sorted(_SHEETS[ref].items())
        )
    }


def _bench(job):
    return _BENCH[job]


def _draft(job):
    return _DRAFTS[job]


JOB = Parameter(("job", "print_job"))
REF = Parameter(("ref", "artwork_sheet"))
FOLD = Call("fold", job="{job}", save_as="fold")
ISSUE = Call("issue", job="{job}", save_as="issued")
ART = Call("artwork", ref="{issued.sheet}", save_as="layout")
BENCH = Call("bench", job="{job}", save_as="sample")
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("fold", _fold),
        ("issue", _issue),
        ("artwork", _artwork),
        ("bench", _bench),
        ("draft", _draft),
    )
}
SCHEMA = Schema(
    "community_print_accessible_fold_reading_sequence",
    (
        Tool(
            "fold",
            ("read_fold_ticket", "fold_opening_route"),
            (
                "Read the documented fold and opening route in sheet slots.",
                "Find the fold method and exposed slot order.",
            ),
            (JOB,),
        ),
        Tool(
            "issue",
            ("get_issued_sheet", "read_artwork_issue"),
            (
                "Read the currently issued artwork sheet ID.",
                "Find the artwork cleared as current, not drafts.",
            ),
            (JOB,),
        ),
        Tool(
            "artwork",
            ("read_sheet_panels", "inspect_imposed_panels"),
            (
                "Read panel headings by sheet slot, flat not folded.",
                "Inspect heading placement on a specific artwork sheet.",
            ),
            (REF,),
        ),
        Tool(
            "bench",
            ("read_folded_sample", "bench_opening_record"),
            (
                "Read the bench sample's sheet ID and observed heading order.",
                "Get the opening order actually seen in the folded mock-up.",
            ),
            (JOB,),
        ),
        Tool(
            "draft",
            ("read_draft_sequence", "get_proposed_panel_order"),
            (
                "Read the editor's proposed linear order, not an issued layout.",
                "Find the panel list in the reading-order draft.",
            ),
            (JOB,),
        ),
    ),
    (
        Task(
            "derive_issued_order",
            (
                (
                    User(
                        (
                            "For {job}, use its fold ticket and issued artwork to give the panel headings in reading order.",
                            "Linearize {job}'s issued foldout as it opens. Give headings, not sheet slots.",
                            "Turn {job}'s current foldout into a heading sequence using the documented opening route, not the draft.",
                        )
                    ),
                    FOLD,
                    ISSUE,
                    ART,
                    Assistant(("Issued {issued.sheet} ({fold.fold}): {order}.",)),
                ),
            ),
            partial(_cases, intent="derive"),
        ),
        Task(
            "verify_folded_sample",
            (
                (
                    User(
                        (
                            "For {job}, derive the issued reading order from the fold ticket and artwork, then verify it against the folded sample from that sheet.",
                            "Check whether {job}'s folded mock-up matches the sequence implied by the fold ticket and issued artwork. Give the issued sequence and any discrepancy.",
                            "What is {job}'s expected heading sequence on opening, and does the bench sample of the issued sheet agree? Use the ticket and issued layout for the expectation.",
                        )
                    ),
                    FOLD,
                    ISSUE,
                    ART,
                    BENCH,
                    Assistant(("Issued order: {order}. {verdict}",)),
                ),
            ),
            partial(_cases, intent="verify"),
        ),
        Task(
            "fold_instructions",
            (
                (
                    User(
                        (
                            "What fold and sheet-slot opening route are documented for {job}?",
                            "Read {job}'s fold ticket. I need the method and slot order, not titles.",
                            "Which slot is exposed when on {job}? Give the documented fold route.",
                        )
                    ),
                    FOLD,
                    Assistant(("{fold.fold}: {fold.route}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "issued_ref",
            (
                (
                    User(
                        (
                            "Which artwork sheet is currently issued for {job}?",
                            "Find {job}'s current artwork reference, not its reading-order draft.",
                            "Give me just the issued sheet ID for {job}.",
                        )
                    ),
                    ISSUE,
                    Assistant(("Issued artwork sheet: {issued.sheet}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "flat_layout",
            (
                (
                    User(
                        (
                            "On sheet {ref}, what's the heading at each flat slot?",
                            "Transcribe {ref}'s artwork panels by slot; don't put them in opening order.",
                            "List headings as placed on {ref}'s imposition drawing.",
                        )
                    ),
                    Call("artwork", ref="{ref}"),
                    Assistant(("Flat placement: {result.panels}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "sample_only",
            (
                (
                    User(
                        (
                            "What order did the bench actually observe for {job}, and on which sheet?",
                            "Read {job}'s bench-fold record. Don't infer an order from the artwork.",
                            "Give the sheet and observed heading sequence of the recorded mock-up for {job}.",
                        )
                    ),
                    BENCH,
                    Assistant(
                        (
                            "Bench record — sheet: {sample.sheet}; observed order: {sample.order}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "editor_draft",
            (
                (
                    User(
                        (
                            "What sequence is proposed in {job}'s editor draft?",
                            "Read {job}'s draft list of panel headings, not the issued reading order.",
                            "What's the editor's suggested linear sequence for {job}?",
                        )
                    ),
                    Call("draft", job="{job}"),
                    Assistant(("Draft order: {result.order}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
