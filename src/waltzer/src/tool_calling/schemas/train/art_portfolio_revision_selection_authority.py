"""Treat uploads, submission decisions and instructor reviews as separate records."""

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


_SLOTS = (
    "cover",
    "process",
    "detail",
    "final",
    "studies",
    "context",
    "installation",
    "sequence",
)
_REVISIONS = tuple(f"v{i}" for i in range(1, 33))


def _records():
    rng = Random(89301)
    specs = list(
        product(
            _SLOTS,
            _REVISIONS,
            ("matched", "index_mismatch", "different_review", "no_approval"),
        )
    )
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x1000, 0x10000), 5 * len(specs)))
    # Each slot sees every upload label; arrival and review are independent.
    uploads = {
        slot: dict(zip(_REVISIONS, rng.sample(_REVISIONS, len(_REVISIONS))))
        for slot in _SLOTS
    }
    for slot, reviewed, outcome in specs:
        work, signoff, review, receipt, other_receipt = (
            f"{next(codes):04x}" for _ in range(5)
        )
        other = rng.choice([value for value in _REVISIONS if value != reviewed])
        approved = other if outcome == "different_review" else reviewed
        uploaded = uploads[slot][reviewed]
        yield (
            (work, slot),
            {
                "approved": approved if outcome != "no_approval" else None,
                "signoff": signoff,
                "reviewed": reviewed,
                "review": review,
                "uploaded": uploaded,
                "receipt": receipt,
                "seen_receipt": other_receipt
                if outcome == "index_mismatch"
                else receipt,
                "seen_revision": other if outcome == "index_mismatch" else approved,
                "outcome": outcome,
            },
        )


_RECORDS = dict(_records())


def _upload(work, slot):
    return {"revision": _RECORDS[work, slot]["uploaded"]}


def _approval(work, slot):
    row = _RECORDS[work, slot]
    if row["approved"] is None:
        return {"decision": "no approved submission"}
    return {"revision": row["approved"], "signoff": row["signoff"]}


def _review(work, slot):
    row = _RECORDS[work, slot]
    return {"revision": row["reviewed"], "review": row["review"]}


def _pin(work, slot, signoff, review):
    row = _RECORDS[work, slot]
    if (
        not row["approved"]
        or row["approved"] != row["reviewed"]
        or (signoff, review) != (row["signoff"], row["review"])
    ):
        return {"status": "no matching review and approval"}
    return {"revision": row["approved"], "receipt": row["receipt"]}


def _observe(work, slot):
    row = _RECORDS[work, slot]
    return {"revision": row["seen_revision"], "receipt": row["seen_receipt"]}


def _cases(rng, count, *, outcome=None, intent="reviewed"):
    pool = {}
    for (work, slot), row in _RECORDS.items():
        if outcome is not None and row["outcome"] != outcome:
            continue
        revision = row[intent]
        if revision is not None:
            pool.setdefault((slot, revision), (work, slot))
    for work, slot in rng.sample(list(pool.values()), count):
        yield {"work": work, "slot": slot}


WORK = Parameter(("work", "artwork_ref"))
SLOT = Parameter(("slot", "portfolio_section"))
SIGNOFF = Parameter(("signoff", "submission_decision_ref"))
REVIEW = Parameter(("review", "review_ref"))
UPLOAD_CALL = Call("upload", work="{work}", slot="{slot}")
APPROVAL_CALL = Call("approval", work="{work}", slot="{slot}", save_as="approval")
REVIEW_CALL = Call("review", work="{work}", slot="{slot}", save_as="reviewed")
PIN = Call(
    "pin",
    work="{work}",
    slot="{slot}",
    signoff="{approval.signoff}",
    review="{reviewed.review}",
    save_as="write",
)
OBSERVE = Call("observe", work="{work}", slot="{slot}", save_as="seen")
REQUEST = User(
    (
        "For {work}'s {slot} slot, pin the approved submission only if the instructor reviewed that same revision. Tell me what was reviewed and check any pin in the index.",
        "What did the instructor review for {work}, slot {slot}? Pin it only if it matches the approved submission, not just an upload. Verify any pin.",
        "Check the instructor's revision for {work}/{slot}. Pin only a matching approved submission, then confirm the entry from the portfolio index.",
    )
)
AUDIT = User(
    (
        "For {work}/{slot}, list the latest upload, approved submission and revision the instructor actually reviewed. Don't change the pin.",
        "Give me the three separate revision records for {work}'s {slot}: upload, sign-off and instructor review. Say if there's no approval.",
        "Read the upload, approval and instructor review for {work}, slot {slot}. Report them separately; no changes.",
    )
)
AUDIT_UPLOAD = Call("upload", work="{work}", slot="{slot}", save_as="uploaded")


def _pin_task(outcome, reply):
    extra = (PIN, OBSERVE) if outcome in ("matched", "index_mismatch") else ()
    return Task(
        outcome,
        ((REQUEST, REVIEW_CALL, APPROVAL_CALL, *extra, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _audit_task(outcome, reply):
    return Task(
        f"audit_{outcome}",
        ((AUDIT, AUDIT_UPLOAD, APPROVAL_CALL, REVIEW_CALL, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SIMULATIONS = {
    "upload": (direct_case, _upload),
    "approval": (direct_case, _approval),
    "review": (direct_case, _review),
    "pin": (direct_case, _pin),
    "observe": (direct_case, _observe),
}

SCHEMA = Schema(
    id="art_portfolio_revision_selection_authority",
    offer_all_tools=True,
    tools=(
        Tool(
            "upload",
            ("read_latest_upload", "latest_uploaded_art"),
            (
                "Read the latest file received for a slot.",
                "Get the most recently uploaded revision, regardless of approval.",
            ),
            (WORK, SLOT),
        ),
        Tool(
            "approval",
            ("read_submission_decision", "approved_portfolio_revision"),
            (
                "Read the approved submission and decision reference.",
                "Find the submission sign-off, if any.",
            ),
            (WORK, SLOT),
        ),
        Tool(
            "review",
            ("read_instructor_review", "reviewed_art_revision"),
            (
                "Read the revision actually reviewed by the instructor.",
                "Get the instructor review and its revision.",
            ),
            (WORK, SLOT),
        ),
        Tool(
            "pin",
            ("pin_portfolio_submission", "set_slot_revision"),
            (
                "Pin a revision with matching submission and review records.",
                "Write the slot selection from two matching records.",
            ),
            (WORK, SLOT, SIGNOFF, REVIEW),
        ),
        Tool(
            "observe",
            ("read_slot_index", "observe_pinned_revision"),
            (
                "Read the portfolio index independently of the writer.",
                "Observe a slot's pinned revision and write receipt.",
            ),
            (WORK, SLOT),
        ),
    ),
    tasks=(
        _pin_task(
            "matched",
            "The instructor reviewed {reviewed.revision}. The index confirms that pin under {seen.receipt}.",
        ),
        _pin_task(
            "index_mismatch",
            "The instructor reviewed {reviewed.revision}. The pin returned {write.revision}/{write.receipt}, but the index shows {seen.revision}/{seen.receipt}; not verified.",
        ),
        _pin_task(
            "different_review",
            "No pin: the instructor reviewed {reviewed.revision}, but the approved submission is {approval.revision}.",
        ),
        _pin_task(
            "no_approval",
            "The instructor reviewed {reviewed.revision}. There's no approved submission, so I didn't pin a revision.",
        ),
        _audit_task(
            "different_review",
            "Latest upload: {uploaded.revision}. Approved: {approval.revision}. Instructor reviewed: {reviewed.revision}. No changes.",
        ),
        _audit_task(
            "no_approval",
            "Latest upload: {uploaded.revision}. No approved submission. Instructor reviewed: {reviewed.revision}. No changes.",
        ),
        Task(
            "read_upload",
            (
                (
                    User(
                        (
                            "What's the last upload for {work}, slot {slot}? I don't need the approval.",
                            "Read the newest file received for {work}/{slot}; leave the pin alone.",
                            "Which file revision did the uploader last send for {work}'s {slot} slot?",
                        )
                    ),
                    UPLOAD_CALL,
                    Assistant(("The latest upload for {slot} is {result.revision}.",)),
                ),
            ),
            partial(_cases, intent="uploaded"),
        ),
        Task(
            "read_review",
            (
                (
                    User(
                        (
                            "Which revision did my instructor actually review for {work}/{slot}?",
                            "Look up instructor feedback for {work}'s {slot} slot; just give me the reviewed revision.",
                            "Read the instructor's revision for {work}, slot {slot}; not the upload.",
                        )
                    ),
                    REVIEW_CALL,
                    Assistant(
                        ("The instructor reviewed {reviewed.revision} for {slot}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_approval",
            (
                (
                    User(
                        (
                            "What did we officially approve for {work}, slot {slot}? Don't pin it.",
                            "Read the submission sign-off for {work}/{slot}; not the most recent upload.",
                            "Which revision was approved for {work}'s {slot} slot, and what's the decision reference?",
                        )
                    ),
                    APPROVAL_CALL,
                    Assistant(
                        ("{approval.revision} was approved under {approval.signoff}.",)
                    ),
                ),
            ),
            partial(_cases, intent="approved"),
        ),
    ),
)
