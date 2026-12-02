"""Keep dated amendments and current sightings separate from a frozen audit."""

from datetime import date, timedelta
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


ITEMS = ("soil rake", "hose reel", "loppers", "dibber", "spade", "border fork")
SHEDS = ("Alder", "Birch", "Maple", "Cedar", "Hazel", "Rowan")
DAYS = tuple(date(2025, 4, day) for day in (3, 7, 11, 15, 19, 23))
OUTCOMES = (
    "posted",
    "wrong_date",
    "already_listed",
    "different_day",
    "unsigned",
    "on_time",
)


def _fixtures():
    rng = Random(21064)
    combinations = tuple(product(ITEMS, SHEDS, DAYS))
    refs = iter(rng.sample(range(1 << 36), len(combinations) * len(OUTCOMES) * 4))
    audits, notes, sightings, amendments = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for item, shed, day in combinations:
            audit, tag, note, receipt = (f"{next(refs):09x}" for _ in range(4))
            expected = day.isoformat()
            line = "listed" if outcome == "already_listed" else "omitted"
            audits[audit, tag] = {"day": expected, "line": line}
            observed = (
                day + timedelta(days=rng.choice((-2, -1, 1, 2)))
                if outcome == "different_day"
                else day
            )
            filed = (
                day
                if outcome == "on_time"
                else max(day, observed) + timedelta(days=rng.randint(1, 4))
            )
            notes[audit, tag] = {
                "note": note,
                "saw_on": observed.isoformat(),
                "filed_on": filed.isoformat(),
                "signed": "no" if outcome == "unsigned" else "yes",
            }
            current = day + timedelta(days=rng.randint(7, 12))
            sightings[tag] = {
                "day": current.isoformat(),
                "seen": rng.choice(("present", "not seen", "not checked")),
            }
            if outcome in ("posted", "wrong_date"):
                effective = expected if outcome == "posted" else filed.isoformat()
                amendments[receipt] = {"tag": tag, "effective_on": effective}
            pools[outcome].append(
                {
                    "audit": audit,
                    "tag": tag,
                    "context": f"{shed} shed / {item} / {expected}",
                }
            )
            notes[note] = (audit, tag, receipt)
    return audits, notes, sightings, amendments, pools


AUDITS, NOTES, SIGHTINGS, AMENDMENTS, POOLS = _fixtures()


def _snapshot(audit, tag):
    return AUDITS[audit, tag]


def _note(audit, tag):
    return NOTES[audit, tag]


def _current(tag):
    return SIGHTINGS[tag]


def _append(audit, note, effective_on):
    note_audit, tag, receipt = NOTES[note]
    if audit != note_audit:
        return {"status": "refused"}
    frozen = AUDITS[audit, tag]
    evidence = NOTES[audit, tag]
    if (
        frozen["line"] != "omitted"
        or effective_on != frozen["day"]
        or evidence["signed"] != "yes"
        or evidence["saw_on"] != effective_on
        or evidence["filed_on"] <= effective_on
    ):
        return {"status": "refused"}
    return {"receipt": receipt}


def _amendment(receipt):
    return AMENDMENTS[receipt]


def _cases(rng, count, *, outcomes):
    if len(outcomes) == 1:
        return rng.sample(POOLS[outcomes[0]], count)
    per_outcome, remainder = divmod(count, len(outcomes))
    cases = [
        case
        for index, outcome in enumerate(outcomes)
        for case in rng.sample(POOLS[outcome], per_outcome + (index < remainder))
    ]
    rng.shuffle(cases)
    return cases


REVIEW = User(
    (
        "{context}: For {tag} in audit {audit}, append a dated correction only for an omission backed by a signed audit-day sighting filed after close. Verify any note and separately report the latest sighting.",
        "{context}: Leave frozen audit {audit} intact. If tag {tag} was omitted and a signed sighting from that day came in late, append and check an audit-day amendment. Check current presence separately.",
        "Check {tag} against audit {audit} ({context}). Only append a correction for an omitted tag with signed evidence of presence that day, filed after close. Confirm the amendment and read the latest count separately.",
    )
)
FINDINGS = {
    "posted": "Amendment {write.receipt} lists {tag} effective {frozen.day}; the frozen snapshot wasn't changed.",
    "wrong_date": "Amendment {write.receipt} appears under {verified.effective_on}, not audit day {frozen.day}. I can't confirm the correction as dated.",
    "already_listed": "The frozen snapshot already lists the tag; I appended nothing.",
    "different_day": "The signed sighting is from {evidence.saw_on}, not the audit day. I appended nothing.",
    "unsigned": "The audit-day sighting is unsigned. I appended nothing.",
    "on_time": "The sighting wasn't filed after the audit day, so it doesn't qualify as a late entry. I appended nothing.",
}
CURRENT_REPLY = " Separately, the {latest.day} count reports {latest.seen}."


def _review(outcome):
    trace = (REVIEW, Call("snapshot", audit="{audit}", tag="{tag}", save_as="frozen"))
    if outcome != "already_listed":
        trace += (Call("note", audit="{audit}", tag="{tag}", save_as="evidence"),)
    if outcome in ("posted", "wrong_date"):
        trace += (
            Call(
                "append",
                audit="{audit}",
                note="{evidence.note}",
                effective_on="{frozen.day}",
                save_as="write",
            ),
            Call("amendment", receipt="{write.receipt}", save_as="verified"),
        )
    trace += (
        Call("current", tag="{tag}", save_as="latest"),
        Assistant((FINDINGS[outcome] + CURRENT_REPLY,)),
    )
    return Task(outcome, (trace,), partial(_cases, outcomes=(outcome,)))


def _lookup(tool, prompts, reply, *outcomes):
    arguments = {"tag": "{tag}"}
    if tool != "current":
        arguments["audit"] = "{audit}"
    return Task(
        tool,
        ((User(prompts), Call(tool, **arguments), Assistant((reply,))),),
        partial(_cases, outcomes=outcomes),
    )


AUDIT = Parameter(("audit", "snapshot_ref"))
TAG = Parameter(("tag", "asset_tag"))
SCHEMA = Schema(
    id="garden_shed_audit_snapshot_late_entry",
    tools=(
        Tool(
            "snapshot",
            ("read_frozen_audit", "get_snapshot_line"),
            (
                "Read the frozen audit day and whether the tag was listed.",
                "Look up the tag's immutable snapshot entry.",
            ),
            (AUDIT, TAG),
        ),
        Tool(
            "note",
            ("read_audit_sighting", "lookup_late_evidence"),
            (
                "Read a sighting's observed day, filing day and signature.",
                "Read the submitted evidence for the audit tag.",
            ),
            (AUDIT, TAG),
        ),
        Tool(
            "current",
            ("read_latest_count", "lookup_current_presence"),
            (
                "Read the latest physical count for a tag, not the audit entry.",
                "Get the latest dated observation of a tagged item.",
            ),
            (TAG,),
        ),
        Tool(
            "append",
            ("append_audit_correction", "file_dated_amendment"),
            (
                "Append a dated correction from a sighting note; don't edit the snapshot.",
                "File an audit amendment effective on the supplied day.",
            ),
            (
                AUDIT,
                Parameter(("note", "evidence_ref")),
                Parameter(("effective_on", "correction_day")),
            ),
        ),
        Tool(
            "amendment",
            ("read_amendment_index", "verify_audit_receipt"),
            (
                "Read the amendment index by receipt to verify the tag and effective day.",
                "Independently look up a correction posting.",
            ),
            (Parameter(("receipt", "amendment_ref")),),
        ),
    ),
    tasks=(
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "snapshot",
            (
                "Was {tag} listed in frozen audit {audit} ({context})?",
                "For {context}, show the untouched snapshot line for {tag} in {audit}.",
                "Check the original audit {audit} for {tag} ({context}), not corrections.",
            ),
            "In the {result.day} snapshot the tag was {result.line}.",
            "already_listed",
            "posted",
        ),
        _lookup(
            "note",
            (
                "When was the sighting of {tag} for audit {audit} made and filed ({context})?",
                "{context}: Read the evidence note for {tag} / {audit}; report dates and signature.",
                "Show the observation date, filing date and signature for {tag} in {audit} ({context}).",
            ),
            "Observed {result.saw_on}; filed {result.filed_on}. Signed: {result.signed}.",
            "different_day",
        ),
        _lookup(
            "current",
            (
                "What does the latest physical count say about tag {tag} ({context})?",
                "{context}: Look up the latest sighting of {tag}, separate from the frozen audit.",
                "Check {tag} in the recent count for {context}; I don't need its snapshot line.",
            ),
            "The {result.day} count reports {result.seen}.",
            "posted",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in {
        "snapshot": _snapshot,
        "note": _note,
        "current": _current,
        "append": _append,
        "amendment": _amendment,
    }.items()
}
