"""Prepare scoped offline disposition drafts from signed terms and an exact scan."""

from datetime import date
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


def _records():
    rng = Random(100463)
    refs = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0xFFFFF), 12_000))
    cases = list(range(4)) * 300
    rng.shuffle(cases)
    shelf_days = iter(rng.sample(range(738_000, 740_000), len(cases)))
    for kind in cases:
        agreement, scan, history, draft, batch, *tags = (next(refs) for _ in range(10))
        today = rng.randrange(10, 24)
        extension = rng.randrange(6, 29)
        hold = rng.randrange(6, 29)
        pickup = rng.randrange(today, 32)
        expected = rng.sample(tags, rng.randrange(1, 5))
        observed = expected.copy()
        if kind == 1:
            observed[rng.randrange(len(observed))] = next(
                tag for tag in tags if tag not in expected
            )
        elif kind == 2:
            observed.pop(rng.randrange(len(observed)))
        rng.shuffle(observed)
        signed = kind != 0
        if today <= hold:
            route, reason = "hold", f"inspection hold through day {hold}"
        elif today <= extension:
            route, reason = "extension", f"extension through day {extension}"
        else:
            route, reason = "pickup", f"pickup appointment on day {pickup}"
        stored_tags = observed.copy()
        drift = rng.choice(("", "", "replace", "add"))
        if drift:
            spare = next(tag for tag in tags if tag not in expected)
            saved_base = expected[:-1] if drift == "replace" else expected
            stored_tags = [*saved_base, spare]
        yield {
            "agreement": agreement,
            "scan": scan,
            "history": history,
            "draft_ref": draft,
            "batch": batch,
            "today": today,
            "signed": signed,
            "hold": hold,
            "extension": extension,
            "pickup": pickup,
            "expected": expected,
            "observed": observed,
            "route": route,
            "reason": reason,
            "shelf_units": rng.randrange(1, 12),
            "shelf_date": date.fromordinal(next(shelf_days)).isoformat(),
            "stored_tags": stored_tags,
        }


_AGREEMENTS = {row["agreement"]: row for row in _records()}
_SCANS = {row["scan"]: row for row in _AGREEMENTS.values()}
_HISTORY = {row["history"]: row for row in _AGREEMENTS.values()}
_DRAFTS = {
    row["draft_ref"]: (row["agreement"], row["today"], row["route"], row["stored_tags"])
    for row in _AGREEMENTS.values()
    if row["signed"] and set(row["expected"]) == set(row["observed"])
}


def _terms(agreement):
    row = _AGREEMENTS[agreement]
    return {
        "signatures": "complete" if row["signed"] else "incomplete",
        "batch": row["batch"],
        "expected": " ".join(row["expected"]),
        "scan_ref": row["scan"],
        "hold_through": row["hold"],
        "extend_through": row["extension"],
        "pickup_day": row["pickup"],
    }


def _scan(scan):
    row = _SCANS[scan]
    return {"tags": " ".join(row["observed"]) or "none", "units": len(row["observed"])}


def _history(snapshot):
    row = _HISTORY[snapshot]
    return {"date": row["shelf_date"], "title_units": row["shelf_units"]}


def _draft(agreement, day, disposition, units):
    row = _AGREEMENTS[agreement]
    if row["draft_ref"] not in _DRAFTS or (day, disposition, units) != (
        str(row["today"]),
        row["route"],
        str(len(row["expected"])),
    ):
        return {"status": "rejected"}
    return {"ref": row["draft_ref"], "disposition": disposition, "units": int(units)}


def _read_draft(draft):
    agreement, day, disposition, tags = _DRAFTS[draft]
    return {
        "agreement": agreement,
        "day": day,
        "disposition": disposition,
        "units": len(tags),
        "tags": " ".join(tags),
    }


def _cases(rng, count, *, authorized=None):
    eligible = []
    for row in _AGREEMENTS.values():
        if authorized is None or (row["draft_ref"] in _DRAFTS) == authorized:
            eligible.append(row)
    for row in rng.sample(eligible, count):
        units = len(row["expected"])
        if not row["signed"]:
            finding = "Signatures are incomplete."
        elif set(row["expected"]) != set(row["observed"]):
            finding = "The scanned tag set does not match the signed manifest."
        else:
            finding = (
                f"The exact copy set matches; use {row['route']} ({row['reason']})."
            )
        comparison = ""
        if row["draft_ref"] in _DRAFTS:
            saved_agreement, saved_day, saved_action, saved_tags = _DRAFTS[
                row["draft_ref"]
            ]
            if (saved_agreement, saved_day) != (row["agreement"], row["today"]):
                comparison = "agreement or day differs"
            elif saved_action != row["route"]:
                comparison = "action differs"
            elif len(saved_tags) != units:
                comparison = "count differs"
            elif set(saved_tags) != set(row["expected"]):
                comparison = "same count, wrong tags"
            else:
                comparison = "scope matches"
        yield {
            "agreement": row["agreement"],
            "scan": row["scan"],
            "snapshot": row["history"],
            "day": row["today"],
            "disposition": row["route"],
            "units": str(units),
            "finding": finding,
            "comparison": comparison,
        }


DRAFT = User(
    (
        "On day {day}, draft under {agreement} only if signed and exact unsold tags match. Prefer hold, then extension, then pickup. Verify saved action, count and tags. Execute nothing.",
        "Check signed terms and the exact scan for {agreement} on day {day}. Draft only if both agree: active hold, else valid extension, else pickup. Compare saved action and copy scope; no live changes.",
        "For {agreement} on day {day}, draft only for a signed agreement with matching tags. Hold before extension before pickup. Read back action, count and tags. Do not execute.",
    )
)
REVIEW = User(
    (
        "What is allowed under {agreement} on day {day}? Require signatures and exact tags: current hold first, then unexpired extension, then pickup. No draft.",
        "Review {agreement} as of day {day}. Compare actual and expected tags before identifying hold, extension or pickup, in that priority. Read only.",
        "On day {day}, does signed agreement {agreement} support hold, extension or pickup for the exact scanned copies? Apply that priority and leave it undrafted.",
    )
)
TERMS = Call("terms", agreement="{agreement}", save_as="terms")
SCAN = Call("scan", scan="{terms.scan_ref}", save_as="physical")
EVIDENCE = "Batch {terms.batch} expected {terms.expected}; scan has {physical.tags} ({physical.units}). {finding}"
STAGE = Call(
    "draft",
    agreement="{agreement}",
    day="{day}",
    disposition="{disposition}",
    units="{units}",
    save_as="staged",
)
READBACK = Call("saved", draft="{staged.ref}", save_as="readback")

SIMULATIONS = {
    "terms": (direct_case, _terms),
    "scan": (direct_case, _scan),
    "history": (direct_case, _history),
    "draft": (direct_case, _draft),
    "saved": (direct_case, _read_draft),
}

AGREEMENT = Parameter(("agreement", "consignment_terms"))
SCHEMA = Schema(
    id="bookshop_consignment_unsold_copy_disposition",
    offer_all_tools=True,
    tools=(
        Tool(
            "terms",
            ("read_disposition_terms", "unsold_copy_agreement"),
            (
                "Read signatures, exact manifest and inclusive hold and extension limits.",
                "Get the signed schedule and physical scan pointer for a batch.",
            ),
            (AGREEMENT,),
        ),
        Tool(
            "scan",
            ("read_unsold_copy_scan", "physical_return_manifest"),
            (
                "Read exact observed unsold tags and count.",
                "Get the independent physical sweep by scan reference.",
            ),
            (Parameter(("scan", "sweep_ref")),),
        ),
        Tool(
            "history",
            ("read_historical_title_count", "posted_stock_snapshot"),
            (
                "Read a dated aggregate title tally, not batch tags.",
                "Get title-level stock from an earlier count.",
            ),
            (Parameter(("snapshot", "stock_tally")),),
        ),
        Tool(
            "draft",
            ("stage_copy_disposition", "prepare_unsold_batch_draft"),
            (
                "Draft the chosen action for one agreement, day and verified quantity. Execute nothing.",
                "Stage a scoped offline hold, extension or pickup proposal.",
            ),
            (
                AGREEMENT,
                Parameter(("day", "review_day")),
                Parameter(("disposition", "draft_action")),
                Parameter(("units", "copy_count")),
            ),
        ),
        Tool(
            "saved",
            ("read_saved_disposition", "get_disposition_draft"),
            (
                "Read saved agreement, day, action, count and tags.",
                "Get saved scope by draft reference.",
            ),
            (Parameter(("draft", "staging_ref")),),
        ),
    ),
    tasks=(
        Task(
            "draft_authorized",
            (
                (
                    DRAFT,
                    TERMS,
                    SCAN,
                    STAGE,
                    READBACK,
                    Assistant(
                        (
                            "{finding} Draft {staged.ref} saved {readback.agreement} day {readback.day}: {readback.disposition}, {readback.units}, tags {readback.tags}; {comparison}. Nothing executed.",
                        )
                    ),
                ),
            ),
            partial(_cases, authorized=True),
        ),
        Task(
            "draft_blocked",
            ((DRAFT, TERMS, SCAN, Assistant((EVIDENCE + " No draft prepared.",))),),
            partial(_cases, authorized=False),
        ),
        Task(
            "review_only",
            ((REVIEW, TERMS, SCAN, Assistant((EVIDENCE + " No draft prepared.",))),),
            _cases,
        ),
        Task(
            "read_schedule",
            (
                (
                    User(
                        (
                            "Read the hold, extension and pickup dates on agreement {agreement} only.",
                            "What deadlines and pickup date are written into {agreement}?",
                            "Get the schedule from {agreement}, without deciding or drafting the disposition.",
                        )
                    ),
                    TERMS,
                    Assistant(
                        (
                            "Signatures {terms.signatures}; hold through day {terms.hold_through}, extension through day {terms.extend_through}, pickup day {terms.pickup_day}.",
                        )
                    ),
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
                            "How many unsold copies were scanned on {scan}, and which tags?",
                            "Show the physical scan {scan}; don't compare with a contract.",
                            "Read the count and tags from unsold sweep {scan}.",
                        )
                    ),
                    Call("scan", scan="{scan}"),
                    Assistant(
                        ("Scan {scan}: {result.units} units; tags {result.tags}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_posted_count",
            (
                (
                    User(
                        (
                            "What title count was posted in older stock snapshot {snapshot}?",
                            "Read the dated aggregate tally {snapshot}, not today's unsold copies.",
                            "Show the original shelf figure from {snapshot}; I only need the historical count.",
                        )
                    ),
                    Call("history", snapshot="{snapshot}"),
                    Assistant(
                        (
                            "Snapshot {snapshot} shows {result.title_units} title units on {result.date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
