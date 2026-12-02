"""Close only individually verified defects in a partially reinspected proof lot."""

from functools import partial
import random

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


_FEATURES = ("caption", "frame", "logo", "folio")


def _records():
    rng = random.Random(82014)
    for lot_no, log_no in zip(
        rng.sample(range(10000, 99999), 1400), rng.sample(range(10000, 99999), 1400)
    ):
        lot, log = f"B{lot_no}", f"I{log_no}"
        revision = rng.randint(3, 17)
        sheets = [f"S{n}" for n in rng.sample(range(101, 999), rng.randint(3, 5))]
        issues = {sheet: rng.choice(_FEATURES) for sheet in sheets}
        observed = {}
        for sheet in rng.sample(sheets, rng.randint(1, len(sheets) - 1)):
            feature = issues[sheet]
            other = rng.choice(tuple(f for f in _FEATURES if f != feature))
            checked_rev = revision + rng.choice((-1, 0, 0, 0))
            scope = rng.choice((feature, feature, feature, other))
            verdict = rng.choice(("pass", "pass", "pass", "fail"))
            observed[sheet] = (checked_rev, scope, verdict)
        edit = rng.choice(
            (
                "updated proof packet",
                "replaced review artwork",
                "published corrected file",
            )
        )
        yield lot, (log, revision, issues, observed, edit)


_LOTS = dict(_records())
_LOGS = {record[0]: lot for lot, record in _LOTS.items()}


def _open_issues(lot):
    log, revision, issues, _, _ = _LOTS[lot]
    return {
        "log": log,
        "rev": revision,
        "issues": ", ".join(f"{s}:{f}" for s, f in issues.items()),
    }


def _witnesses(log):
    seen = _LOTS[_LOGS[log]][3]
    return {
        "rows": "; ".join(
            f"{s} r{rev} {scope} {verdict}" for s, (rev, scope, verdict) in seen.items()
        )
    }


def _states(lot, log):
    _, revision, issues, _, _ = _LOTS[lot]
    observations = _LOTS[_LOGS[log]][3] if _LOGS.get(log) == lot else {}
    for sheet, feature in issues.items():
        if sheet not in observations:
            yield sheet, "not inspected"
            continue
        checked_rev, scope, verdict = observations[sheet]
        reasons = []
        if checked_rev != revision:
            reasons.append("stale revision")
        if scope != feature:
            reasons.append("wrong feature")
        if verdict != "pass":
            reasons.append("failed check")
        yield sheet, "/".join(reasons)


def _reconcile(lot, log):
    verified, unresolved = [], []
    for sheet, reason in _states(lot, log):
        if reason:
            unresolved.append(f"{sheet}: {reason}")
        else:
            verified.append(sheet)
    return {
        "corrected": ", ".join(verified) or "none",
        "unresolved": "; ".join(unresolved),
    }


def _revision(lot):
    _, revision, _, _, edit = _LOTS[lot]
    return {"rev": revision, "edit": edit}


def _close(lot, log, sheet):
    if dict(_states(lot, log)).get(sheet) != "":
        return {"status": "not closed"}
    return {"status": "closed"}


def _cases(rng, count, *, eligible=None):
    if eligible is None:
        for lot in rng.sample(tuple(_LOTS), count):
            yield {"lot": lot, "log": _LOTS[lot][0]}
        return
    candidates = []
    for lot, record in _LOTS.items():
        options = [
            sheet
            for sheet, reason in _states(lot, record[0])
            if (not reason) == eligible
        ]
        if options:
            candidates.append((lot, options))
    for lot, options in rng.sample(candidates, count):
        yield {"lot": lot, "sheet": rng.choice(options)}


LOT = Parameter(("lot", "proof_batch"))
LOG = Parameter(("log", "reinspection_register"))
SHEET = Parameter(("sheet", "proof_sheet"))
OPEN = Call("issues", lot="{lot}", save_as="register")
MATCH = Call("reconcile", lot="{lot}", log="{register.log}")
CLOSE_REQUEST = User(
    (
        "Close the defect on {sheet} in {lot} only if the reinspection verifies it. Leave other sheets alone.",
        "For lot {lot}, mark {sheet} closed if its current correction was actually verified; otherwise leave it open.",
        "Check {sheet} in {lot}. You may close that sheet's defect only with a passing check on the right feature and revision.",
    )
)
SUMMARY = Assistant(
    ("Verified corrected: {result.corrected}. Unresolved: {result.unresolved}.",)
)

SIMULATIONS = {
    "issues": (direct_case, _open_issues),
    "witnesses": (direct_case, _witnesses),
    "reconcile": (direct_case, _reconcile),
    "revision": (direct_case, _revision),
    "close": (direct_case, _close),
}

SCHEMA = Schema(
    id="bookmark_print_proof_reinspection_evidence_state",
    offer_all_tools=True,
    tools=(
        Tool(
            "issues",
            ("open_proof_defects", "correction_scope_register"),
            (
                "Read open sheet defects, expected revision and linked inspection log.",
                "List affected features and the evidence register for this lot.",
            ),
            (LOT,),
        ),
        Tool(
            "witnesses",
            ("reinspection_witness_rows", "read_followup_log"),
            (
                "Read actual inspection revision, checked feature and verdict per witnessed sheet.",
                "Read raw reinspection observations, not closure status.",
            ),
            (LOG,),
        ),
        Tool(
            "reconcile",
            ("verify_sheet_corrections", "reconcile_proof_evidence"),
            (
                "Compare scoped defects with the inspection log for revision, feature and pass.",
                "Partition verified corrections and open issues against the named log.",
            ),
            (LOT, LOG),
        ),
        Tool(
            "revision",
            ("correction_revision_note", "read_proof_change"),
            (
                "Read the current correction revision and publication note.",
                "Look up the latest proof packet revision entry.",
            ),
            (LOT,),
        ),
        Tool(
            "close",
            ("close_verified_sheet", "record_defect_closure"),
            (
                "Record closure for one sheet only with matching, passing log evidence.",
                "Close an individually verified sheet defect using its lot and log.",
            ),
            (LOT, LOG, SHEET),
        ),
    ),
    tasks=(
        Task(
            "linked_review",
            (
                (
                    User(
                        (
                            "For {lot}, split verified corrections from unresolved sheets using the linked evidence. Don't close anything.",
                            "Which sheets in {lot} were confirmed fixed and which are still pending? Use the lot's linked log, read only.",
                            "Audit reinspection coverage for {lot}. Report verified and unresolved IDs, no changes.",
                        )
                    ),
                    OPEN,
                    MATCH,
                    SUMMARY,
                ),
            ),
            _cases,
        ),
        Task(
            "specified_evidence",
            (
                (
                    User(
                        (
                            "Reconcile defects in {lot} against reinspection register {log}. Which corrections are verified?",
                            "Use only log {log} to verify which sheets in {lot} were corrected; list what remains open.",
                            "Cross-check {lot} and {log} for revision and feature coverage, without changing status.",
                        )
                    ),
                    Call("reconcile", lot="{lot}", log="{log}"),
                    SUMMARY,
                ),
            ),
            _cases,
        ),
        Task(
            "raw_witnesses",
            (
                (
                    User(
                        (
                            "Read the actual reinspection rows in {log}. No closure decision.",
                            "Which sheets, revisions, features and verdicts were observed in {log}?",
                            "Show the witness entries in {log} as recorded, without filling in omitted sheets.",
                        )
                    ),
                    Call("witnesses", log="{log}"),
                    Assistant(("Reinspection rows: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "latest_revision",
            (
                (
                    User(
                        (
                            "What is the latest correction revision and note for {lot}?",
                            "Read the current proof packet publication entry for {lot}.",
                            "Which correction revision is current for {lot}, and what update is logged?",
                        )
                    ),
                    Call("revision", lot="{lot}"),
                    Assistant(("Revision {result.rev}: {result.edit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "conditional_close_verified",
            (
                (
                    CLOSE_REQUEST,
                    OPEN,
                    MATCH,
                    Call(
                        "close",
                        lot="{lot}",
                        log="{register.log}",
                        sheet="{sheet}",
                        save_as="closure",
                    ),
                    Assistant(("{sheet}: {closure.status}. No other sheet changed.",)),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "conditional_close_unresolved",
            (
                (
                    CLOSE_REQUEST,
                    OPEN,
                    MATCH,
                    Assistant(
                        (
                            "{sheet} remains open: no matching passing inspection. No changes were made.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
    ),
)
