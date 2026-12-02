"""Freeze packet manifests at the revision named by an exact approval."""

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
    rng = Random(35891)
    sources, approvals, archives = {}, {}, {}
    pools = {
        key: []
        for key in (
            "original",
            "reapproved",
            "other",
            "wrong_scope",
            "missing",
            "wrong_packet",
            "match",
            "drift",
        )
    }
    for outcome in (
        "original",
        "reapproved",
        "other",
        "wrong_scope",
        "missing",
        "wrong_packet",
    ):
        for _ in range(232):
            packet, approval, archive = (
                f"{prefix}-{rng.randrange(1 << 36):09x}" for prefix in ("B", "A", "F")
            )
            versions = tuple(
                f"r{number}" for number in sorted(rng.sample(range(2, 109), 3))
            )
            index = {
                "original": 0,
                "reapproved": 2,
                "other": 1,
                "wrong_scope": 2,
                "missing": 1,
                "wrong_packet": 2,
            }[outcome]
            pinned = versions[index]
            scope = (
                rng.choice(("cover only", "layout only"))
                if outcome == "wrong_scope"
                else "full packet"
            )
            sources[packet] = {
                "latest": versions[-1],
                "initial": versions[0],
                "retained": tuple(
                    version
                    for version in versions
                    if outcome != "missing" or version != pinned
                ),
                "note": rng.choice(
                    ("Updated diagram", "Reordered exhibits", "Corrected schedule")
                ),
            }
            owner = packet
            if outcome == "wrong_packet":
                owner = f"B-{rng.randrange(1 << 36):09x}"
                sources[owner] = sources[packet]
            approvals[approval] = (
                owner,
                pinned,
                scope,
                "reapproval" if index else "initial",
            )
            row = {"packet": packet, "approval": approval, "archive": archive}
            pools[outcome].append(row)
            if outcome == "missing":
                continue
            archived_packet, archived_revision = packet, pinned
            if outcome == "wrong_packet":
                archived_packet = rng.choice((packet, owner))
            elif outcome != "wrong_scope":
                if rng.random() < 0.22:
                    archived_packet = f"B-{rng.randrange(1 << 36):09x}"
                    sources[archived_packet] = sources[packet]
                elif rng.random() < 0.65:
                    archived_revision = rng.choice(versions)
            archives[archive] = (archived_packet, archived_revision)
            valid = (
                archived_packet == owner == packet
                and archived_revision == pinned
                and scope == "full packet"
            )
            pools["match" if valid else "drift"].append(row)
    return sources, approvals, archives, pools


SOURCES, APPROVALS, ARCHIVES, POOLS = _fixtures()


def _cases(rng, count, *, pool):
    yield from (rng.choice(POOLS[pool]) for _ in range(count))


def _approval(approval):
    packet, version, scope, kind = APPROVALS[approval]
    return {"packet": packet, "pin": version, "scope": scope, "kind": kind}


def _source(packet, revision):
    source = SOURCES[packet]
    return {
        "latest": source["latest"],
        "initial": source["initial"],
        "pin_state": "retained" if revision in source["retained"] else "missing",
    }


def _latest(packet):
    source = SOURCES[packet]
    return {"revision": source["latest"], "change": source["note"]}


def _freeze(packet, approval, revision):
    owner, pin, scope, _ = APPROVALS[approval]
    if (
        packet != owner
        or revision != pin
        or scope != "full packet"
        or revision not in SOURCES[packet]["retained"]
    ):
        return {"status": "refused"}
    return {"frozen": revision}


def _archive(archive):
    packet, version = ARCHIVES[archive]
    return {"packet": packet, "frozen": version}


FREEZE = User(
    (
        "Freeze the manifest for {packet} under approval {approval}, not just the newest source.",
        "Create {packet}'s local freeze using the exact revision cleared by {approval}.",
        "Record the revision authorized by {approval} for {packet}; only freeze a retained, fully approved source.",
    )
)
AUDIT = User(
    (
        "Is {archive} a valid full-packet freeze of {packet} under approval {approval}? Don't change it.",
        "Verify the packet and pinned revision recorded in {archive} against full approval {approval} for {packet}.",
        "Audit {archive} for {packet}: do the frozen packet and revision fall within the full scope of {approval}?",
    )
)
APPROVAL = Call("approval", approval="{approval}", save_as="entry")
SOURCE = Call("source", packet="{packet}", revision="{entry.pin}", save_as="source")


def _task(task_id, pool, *trace):
    return Task(task_id, (trace,), partial(_cases, pool=pool))


def _freeze_task(outcome):
    if outcome == "wrong_packet":
        return _task(
            outcome,
            outcome,
            FREEZE,
            APPROVAL,
            Assistant(
                (
                    "Approval {approval} belongs to {entry.packet}, not {packet}. No freeze was made.",
                )
            ),
        )
    if outcome == "wrong_scope":
        return _task(
            outcome,
            outcome,
            FREEZE,
            APPROVAL,
            Assistant(
                (
                    "Approval {approval} covers {entry.scope}, not the full packet. No freeze was made.",
                )
            ),
        )
    if outcome == "missing":
        return _task(
            outcome,
            outcome,
            FREEZE,
            APPROVAL,
            SOURCE,
            Assistant(
                (
                    "Approved revision {entry.pin} isn't retained. I didn't substitute {source.latest} or freeze anything.",
                )
            ),
        )
    reply = {
        "reapproved": "Froze {result.frozen}; the full reapproval names that revision and it is also the latest source.",
        "other": "Froze {result.frozen}, the revision named by {approval}, rather than either initial {source.initial} or latest {source.latest}.",
        "original": "Froze {result.frozen}, the original approved revision. I didn't substitute latest source {source.latest}.",
    }[outcome]
    return _task(
        outcome,
        outcome,
        FREEZE,
        APPROVAL,
        SOURCE,
        Call(
            "freeze", packet="{packet}", approval="{approval}", revision="{entry.pin}"
        ),
        Assistant((reply,)),
    )


def _audit_task(outcome):
    reply = (
        "Yes. Both records name {packet} at {entry.pin}, with full-packet approval. No edits made."
        if outcome == "match"
        else "No valid full-packet match for {packet}. Approval: {entry.packet} at {entry.pin} ({entry.scope}); "
        "manifest: {stored.packet} at {stored.frozen}. No edits made."
    )
    return _task(
        f"audit_{outcome}",
        outcome,
        AUDIT,
        APPROVAL,
        Call("archive", archive="{archive}", save_as="stored"),
        Assistant((reply,)),
    )


PACKET = Parameter(("packet", "bundle"))
APPROVAL_ID = Parameter(("approval", "signoff_ref"))
REVISION = Parameter(("revision", "source_version"))
ARCHIVE = Parameter(("archive", "freeze_ref"))
SCHEMA = Schema(
    id="workplace_packet_revision_freeze_manifest",
    offer_all_tools=True,
    tools=(
        Tool(
            "approval",
            ("read_approval_pin", "signoff_record"),
            (
                "Read a signoff's packet, pin and scope, including whether it's a reapproval.",
                "Look up one approval's exact packet revision and scope.",
            ),
            (APPROVAL_ID,),
        ),
        Tool(
            "source",
            ("check_retained_revision", "source_pin_status"),
            (
                "Check retention of a specific source revision and report latest.",
                "Read availability of a candidate revision alongside the current head.",
            ),
            (PACKET, REVISION),
        ),
        Tool(
            "latest",
            ("latest_source_note", "source_head"),
            (
                "Read the latest source revision and its change note.",
                "Show current source metadata, not signoff.",
            ),
            (PACKET,),
        ),
        Tool(
            "freeze",
            ("freeze_approved_revision", "write_freeze_manifest"),
            (
                "Write a local freeze at the retained full approval revision.",
                "Create a manifest bound to a signoff and revision.",
            ),
            (PACKET, APPROVAL_ID, REVISION),
        ),
        Tool(
            "archive",
            ("read_frozen_manifest", "stored_freeze_pin"),
            (
                "Read the packet and revision recorded in a saved freeze.",
                "Inspect the archived manifest's pin without rewriting it.",
            ),
            (ARCHIVE,),
        ),
    ),
    tasks=(
        *(
            _freeze_task(outcome)
            for outcome in (
                "original",
                "reapproved",
                "other",
                "wrong_scope",
                "missing",
                "wrong_packet",
            )
        ),
        *(_audit_task(outcome) for outcome in ("match", "drift")),
        _task(
            "latest_only",
            "original",
            User(
                (
                    "What's the current source revision for {packet} and what changed?",
                    "Show the latest edit note and revision on {packet}. Don't freeze.",
                    "Read the revision and change note at {packet}'s source head.",
                )
            ),
            Call("latest", packet="{packet}"),
            Assistant(("Latest: {result.revision}. Change: {result.change}.",)),
        ),
        _task(
            "frozen_only",
            "drift",
            User(
                (
                    "What's actually recorded in freeze {archive}?",
                    "Read the manifest pin in {archive}; don't compare to latest.",
                    "Give me the packet and revision stored in {archive}.",
                )
            ),
            Call("archive", archive="{archive}"),
            Assistant(("It records {result.packet} at {result.frozen}.",)),
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("approval", _approval),
        ("source", _source),
        ("latest", _latest),
        ("freeze", _freeze),
        ("archive", _archive),
    )
}
