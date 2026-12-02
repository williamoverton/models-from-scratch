"""Apply a documented library classification to a finalized shortage report."""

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

PIECES = (
    "map card",
    "red counter",
    "score disc",
    "round marker",
    "oak token",
    "blue pawn",
)
LABELS = ("lendable", "lend with note", "staff review", "not lendable")
BRANCHES = (
    "confirmed",
    "view_drift",
    "draft",
    "no_rule",
    "out_of_range",
    "unchanged",
    "locked",
)


def _fixtures():
    rng = Random(56341)
    records, views = {}, {}
    pools = {branch: [] for branch in BRANCHES}
    cases = rng.sample(range(10000, 99999), 256 * len(BRANCHES))
    receipts = iter(rng.sample(range(0x100000, 0x1000000), 512))
    for number, branch in zip(cases, BRANCHES * 256, strict=True):
        case = f"MP-{number}"
        edition = rng.choice(("2A/en", "2B/en", "3A/fr", "3B/de", "4A/en", "4A/nl"))
        piece = rng.choice(PIECES)
        missing = rng.randint(2, 6)
        limit = missing + rng.randint(0, 2) if branch != "out_of_range" else missing - 1
        prescribed, previous = rng.sample(LABELS, 2)
        current = prescribed if branch == "unchanged" else previous
        receipt = None
        if branch in ("confirmed", "view_drift"):
            receipt = f"{next(receipts):06x}"
            # Circulation reads from its own export, which can still have the old label.
            views[receipt] = prescribed if branch == "confirmed" else previous
        records[case] = (
            edition,
            piece,
            missing,
            branch != "draft",
            None if branch == "no_rule" else (limit, prescribed),
            current,
            branch == "locked",
            receipt,
        )
        pools[branch].append(case)
    return records, pools, views


RECORDS, POOLS, CIRCULATION = _fixtures()


def _shortage(case):
    edition, piece, missing, final, *_ = RECORDS[case]
    return {
        "edition": edition,
        "piece": piece,
        "missing": missing,
        "status": "final" if final else "draft",
    }


def _policy(case):
    rule = RECORDS[case][4]
    if rule is None:
        return {"summary": "no exact rule"}
    limit, label = rule
    return {
        "max_missing": limit,
        "label": label,
        "summary": f"1–{limit} missing → {label}",
    }


def _current(case):
    _, _, _, _, _, label, locked, _ = RECORDS[case]
    return {"label": label, "editing": "locked" if locked else "open"}


def _record(case, classification):
    _, _, missing, final, rule, current, locked, receipt = RECORDS[case]
    if not receipt or not final or rule is None or locked or classification == current:
        return {"status": "not changed"}
    limit, label = rule
    if not 1 <= missing <= limit or classification != label:
        return {"status": "not changed"}
    return {"receipt": receipt, "recorded": label}


def _published(receipt):
    return {"published": CIRCULATION[receipt]}


def _cases(rng, count, *, branch=None):
    for case in rng.sample(POOLS[branch] if branch else tuple(RECORDS), count):
        yield {"case": case}


REQUEST = User(
    (
        "For {case}, change the lending label only if the final shortage has a covering exact rule and the label differs and is editable. Verify any change in circulation.",
        "Classify {case} from the documented edition-and-piece rule, not gameplay. Require a final count and a covering range; write only a needed, unlocked change and check circulation.",
        "Review {case}: if the final count is covered by the exact policy, update a different, unlocked lending label. Verify any write in the circulation view.",
    )
)
SHORTAGE = Call("shortage", save_as="report", case="{case}")
POLICY = Call("policy", save_as="rule", case="{case}")
CURRENT = Call("current", save_as="current", case="{case}")
FAILURES = {
    "draft": ((SHORTAGE,), "No change: the shortage report is still a draft."),
    "no_rule": (
        (SHORTAGE, POLICY),
        "No change: no exact rule for {report.piece} in edition {report.edition}.",
    ),
    "out_of_range": (
        (SHORTAGE, POLICY),
        "No change: {report.missing} are missing and the rule covers only up to {rule.max_missing}.",
    ),
    "unchanged": (
        (SHORTAGE, POLICY, CURRENT),
        "No change needed: the editable label already reads {current.label}, as the rule prescribes.",
    ),
    "locked": (
        (SHORTAGE, POLICY, CURRENT),
        "No change: the rule prescribes {rule.label}, but the current label is locked.",
    ),
}


def _workflow(branch):
    if branch in FAILURES:
        calls, reply = FAILURES[branch]
    else:
        calls = (
            SHORTAGE,
            POLICY,
            CURRENT,
            Call(
                "record", save_as="write", case="{case}", classification="{rule.label}"
            ),
            Call("published", save_as="view", receipt="{write.receipt}"),
        )
        reply = (
            "Circulation confirms the recorded label: {view.published}. Receipt {write.receipt}."
            if branch == "confirmed"
            else "Receipt {write.receipt} reports {write.recorded}, but circulation shows {view.published}; the change is not verified."
        )
    return Task(
        branch,
        ((REQUEST, *calls, Assistant((reply,))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, case="{case}"), Assistant((reply,))),), _cases
    )


CASE = Parameter(("case", "shortage_case"))
SCHEMA = Schema(
    "board_game_library_missing_piece_playability",
    (
        Tool(
            "shortage",
            ("read_missing_piece_report", "recorded_piece_shortage"),
            (
                "Read the count, edition and report status.",
                "Get the recorded missing part and count.",
            ),
            (CASE,),
        ),
        Tool(
            "policy",
            ("exact_lending_rule", "read_shortage_policy"),
            (
                "Find the rule for the reported edition and piece.",
                "Read the exact documented shortage band.",
            ),
            (CASE,),
        ),
        Tool(
            "current",
            ("read_lending_label", "lending_label_state"),
            (
                "Read the current label and edit lock.",
                "Get the copy's saved circulation classification.",
            ),
            (CASE,),
        ),
        Tool(
            "record",
            ("record_lending_label", "set_copy_classification"),
            (
                "Save a documented lending classification.",
                "Write the authorized label on the copy record.",
            ),
            (CASE, Parameter(("classification", "label"))),
        ),
        Tool(
            "published",
            ("read_circulation_export", "published_lending_label"),
            (
                "Read circulation's label by receipt.",
                "Check the independently exported label.",
            ),
            (Parameter(("receipt", "change_ref")),),
        ),
    ),
    (
        *(_workflow(branch) for branch in BRANCHES),
        _lookup(
            "shortage",
            (
                "What was reported missing on {case}?",
                "Read the actual shortage tally for {case}; no reclassification.",
                "On {case}, give me the missing piece, count and report status.",
            ),
            "{result.status} report for {result.edition}: {result.missing} × {result.piece} missing.",
        ),
        _lookup(
            "policy",
            (
                "What does the exact lending rule say for {case}?",
                "Read the documented band for the part and edition in {case}; don't edit the label.",
                "For {case}, give me the policy row, not a gameplay judgment.",
            ),
            "Documented policy: {result.summary}.",
        ),
        _lookup(
            "current",
            (
                "Which lending label is recorded now on {case}?",
                "Read the saved label and lock on {case}; no reassessment.",
                "For {case}, check the current classification, not what the policy might assign.",
            ),
            "Current label: {result.label}. Editing: {result.editing}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "shortage": (direct_case, _shortage),
    "policy": (direct_case, _policy),
    "current": (direct_case, _current),
    "record": (direct_case, _record),
    "published": (direct_case, _published),
}
