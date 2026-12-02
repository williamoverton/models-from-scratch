"""Count distinct park features only after resolving overlapping reporting units."""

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


def _reports():
    rng = Random(31861)
    strata = [
        (state, overlap, archive_diff)
        for state in ("complete", "missing", "partial", "other revision")
        for overlap in (False, True)
        for archive_diff in (False, True)
        for _ in range(224)
    ]
    rng.shuffle(strata)
    ids = iter(rng.sample(range(0x10000, 0x100000), len(strata) * 12))
    for state, overlap, archive_diff in strata:
        report, crosswalk, rev, other, *features = (
            f"{next(ids):05X}" for _ in range(12)
        )
        a = features[: rng.choice((2, 3, 4))]
        b = features[4 : 4 + rng.choice((2, 3, 4))]
        if overlap:
            shared = rng.randint(1, min(len(a), len(b)))
            b[:shared] = rng.sample(a, shared)
        unique = len(set(a) | set(b))
        archived = unique + rng.choice((1, 2)) if archive_diff else unique
        # IDs are stable across both units. List order is not evidence of membership.
        rng.shuffle(a)
        rng.shuffle(b)
        yield (
            report,
            (
                crosswalk,
                rev,
                other if state == "other revision" else rev,
                state,
                a,
                b,
                archived,
            ),
        )


_REPORTS = dict(_reports())
_CROSSWALKS = {row[0]: report for report, row in _REPORTS.items()}


def _units(report):
    crosswalk, rev, _, _, a, b, _ = _REPORTS[report]
    return {"A": len(a), "B": len(b), "rev": rev, "crosswalk": crosswalk}


def _crosswalk(crosswalk):
    _, _, rev, state, a, b, _ = _REPORTS[_CROSSWALKS[crosswalk]]
    if state == "missing":
        return {"status": "unavailable"}
    return {"A": a, "B": b[:-1] if state == "partial" else b, "rev": rev}


def _distinct(row):
    return len(set(row[4]) | set(row[5]))


def _memberships(row):
    return len(row[4]) + len(row[5])


def _basis_issue(row):
    return {
        "complete": "",
        "missing": "crosswalk unavailable",
        "partial": "B mapping is incomplete",
        "other revision": "crosswalk revision doesn't match",
    }[row[3]]


def _note_issue(row):
    return _basis_issue(row) or (
        "no duplicate memberships" if _distinct(row) == _memberships(row) else ""
    )


def _preview(report):
    row = _REPORTS[report]
    issue = _note_issue(row)
    if issue:
        return {"reason": issue}
    return {"memberships": _memberships(row), "distinct": _distinct(row)}


def _stage(crosswalk, unique_count):
    row = _REPORTS[_CROSSWALKS[crosswalk]]
    if _note_issue(row) or unique_count != str(_distinct(row)):
        return {"status": "refused"}
    return {"status": "staged"}


def _archive(report):
    return {"distinct": _REPORTS[report][-1]}


def _cases(rng, count, *, basis=None, eligible=None, agreement=None):
    pool = []
    for report, row in _REPORTS.items():
        issue = _basis_issue(row)
        unique = _distinct(row)
        if basis is not None and basis != (not issue):
            continue
        if eligible is not None and eligible != (not _note_issue(row)):
            continue
        finding = (
            "unverifiable" if issue else "agrees" if unique == row[-1] else "differs"
        )
        if agreement is not None and agreement != finding:
            continue
        pool.append(
            {
                "report": report,
                "crosswalk": row[0],
                "unique": str(unique),
                "memberships": _memberships(row),
                "basis_issue": issue,
                "note_issue": _note_issue(row),
            }
        )
    return rng.sample(pool, count)


REPORT = Parameter(("report", "coverage_rollup"))
CROSSWALK = Parameter(("crosswalk", "feature_id_map"))
UNITS = Call("units", report="{report}", save_as="units")
IDS = Call("crosswalk", crosswalk="{units.crosswalk}", save_as="ids")
ARCHIVE = Call("archive", report="{report}", save_as="archived")
COMPARE = User(
    (
        "For {report}, separate the sum of unit memberships from the count of distinct mapped features.",
        "Does adding A and B for {report} give me a unique feature count? Check the ID crosswalk, not just the two totals.",
        "How many reporting memberships and how many unique features does {report} support? Don't guess if the ID map is incomplete.",
    )
)
STAGE = User(
    (
        "For {report}, stage a deduplication note only if the same-revision crosswalk covers both units and the membership sum overcounts distinct IDs.",
        "Stage a counting-basis correction for {report} only if its full, matching crosswalk proves overlap. Keep both unit counts unchanged.",
        "If {report}'s current crosswalk completely maps A and B and repeats feature IDs across them, queue a note with the distinct count. Otherwise no changes.",
    )
)
PREVIEW = User(
    (
        "Show the deduplication-note preview for {report} if eligible, but don't stage it.",
        "Preview a unique-count correction for {report} without saving anything. Say why if unavailable.",
        "Can {report} make an overlap note? Run its read-only preview; don't queue it.",
    )
)
VERIFY = User(
    (
        "Check whether the archived distinct count for {report} is supported by deduping the current rollup's stable IDs. No edits.",
        "Start with {report}'s archived count, then verify against the matching ID crosswalk; don't substitute unit totals.",
        "Reconcile the archived unique count for {report} with the feature IDs independently. Leave all records alone.",
    )
)

SIMULATIONS = {
    "units": (direct_case, _units),
    "crosswalk": (direct_case, _crosswalk),
    "preview": (direct_case, _preview),
    "stage": (direct_case, _stage),
    "archive": (direct_case, _archive),
}

SCHEMA = Schema(
    id="park_survey_coverage_aggregation_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "units",
            ("read_reporting_units", "open_unit_rollup"),
            (
                "Read A and B membership counts and the linked crosswalk reference.",
                "Fetch per-unit totals and reporting revision, not a distinct count.",
            ),
            (REPORT,),
        ),
        Tool(
            "crosswalk",
            ("read_feature_crosswalk", "resolve_reporting_feature_ids"),
            (
                "Read stable feature ID membership by unit for one crosswalk revision.",
                "Fetch mappings for deduplication, including partial or unavailable maps.",
            ),
            (CROSSWALK,),
        ),
        Tool(
            "preview",
            ("preview_deduplication_note", "draft_count_basis_note"),
            (
                "Preview an overlap note only with a complete matching ID map.",
                "Check counting-basis note eligibility without recording a change.",
            ),
            (REPORT,),
        ),
        Tool(
            "stage",
            ("stage_count_basis_note", "queue_deduplication_note"),
            (
                "Stage a distinct-count note against a full current crosswalk with overlap.",
                "Queue a deduplication note using stable ID evidence; do not change unit totals.",
            ),
            (CROSSWALK, Parameter(("unique_count", "distinct_feature_count"))),
        ),
        Tool(
            "archive",
            ("read_archived_distinct_count", "open_feature_count_archive"),
            (
                "Read the previously filed distinct count, not a fresh calculation.",
                "Get the independent archive's claimed unique feature count.",
            ),
            (REPORT,),
        ),
    ),
    tasks=(
        Task(
            "compare_supported",
            (
                (
                    COMPARE,
                    UNITS,
                    IDS,
                    Assistant(
                        (
                            "A {units.A} + B {units.B} = {memberships} unit memberships. Deduplicating stable IDs gives {unique} distinct features across those units.",
                        )
                    ),
                ),
            ),
            partial(_cases, basis=True),
        ),
        Task(
            "compare_unsupported",
            (
                (
                    COMPARE,
                    UNITS,
                    IDS,
                    Assistant(
                        (
                            "A {units.A} + B {units.B} = {memberships} memberships, not a verified distinct count: {basis_issue}.",
                        )
                    ),
                ),
            ),
            partial(_cases, basis=False),
        ),
        Task(
            "stage_overlap_note",
            (
                (
                    STAGE,
                    UNITS,
                    IDS,
                    Call(
                        "stage", crosswalk="{units.crosswalk}", unique_count="{unique}"
                    ),
                    Assistant(
                        (
                            "Note {result.status}: {unique} distinct IDs across {memberships} memberships. Unit counts unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "withhold_overlap_note",
            (
                (
                    STAGE,
                    UNITS,
                    IDS,
                    Assistant(
                        ("No note staged: {note_issue}. Unit counts unchanged.",)
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        *(
            Task(
                f"preview_{kind}",
                ((PREVIEW, Call("preview", report="{report}"), Assistant((reply,))),),
                partial(_cases, eligible=eligible),
            )
            for kind, eligible, reply in (
                (
                    "draft",
                    True,
                    "Preview only: {result.distinct} distinct feature IDs across {result.memberships} memberships.",
                ),
                ("ineligible", False, "No draft: {result.reason}."),
            )
        ),
        *(
            Task(
                f"verify_{finding}",
                ((VERIFY, ARCHIVE, UNITS, IDS, Assistant((reply,))),),
                partial(_cases, agreement=finding),
            )
            for finding, reply in (
                (
                    "agrees",
                    "The archive's {archived.distinct} distinct features agree with the {unique} unique IDs in the current crosswalk.",
                ),
                (
                    "differs",
                    "The archive claims {archived.distinct}; deduplication of the matching crosswalk gives {unique}. The counts differ.",
                ),
                (
                    "unverifiable",
                    "The archive claims {archived.distinct}; I can't verify it: {basis_issue}.",
                ),
            )
        ),
        Task(
            "crosswalk_only",
            (
                (
                    User(
                        (
                            "Which stable feature IDs are listed under A and B in crosswalk {crosswalk}? Don't read the rollup.",
                            "Read crosswalk {crosswalk} as filed, including its revision and IDs per unit.",
                            "For feature crosswalk {crosswalk}, show the actual mappings, not the archive's count.",
                        )
                    ),
                    Call("crosswalk", crosswalk="{crosswalk}"),
                    Assistant(
                        (
                            "Crosswalk revision {result.rev}: A {result.A}; B {result.B}.",
                        )
                    ),
                ),
            ),
            partial(_cases, basis=True),
        ),
    ),
)
