"""Apply authenticated attribution corrections only to a club minutes draft."""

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


_PROFILES = (
    "preserved",
    "source_differs",
    "unsigned",
    "wrong_line",
    "wrong_member",
    "unlisted",
)
_NAMES = ("Jo Ellis", "Sam Ford", "Lee Shaw", "Ari Park", "Drew Bell", "Kit Cole")
_REMARKS = (
    "offered to book the hall",
    "suggested the library display",
    "raised the printing cost",
    "volunteered to take notes",
    "suggested moving the picnic",
)


def _records():
    rng = Random(92653)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 13 * len(profiles)))
    for profile in profiles:
        (
            line,
            other,
            batch,
            ruling,
            source,
            snapshot,
            old,
            member_a,
            member_b,
            namesake,
            a,
            b,
            unrelated,
        ) = (f"{next(refs):05X}" for _ in range(13))
        name_a, name_b = rng.sample(_NAMES, 2)
        if rng.choice((True, False)):
            name_b = name_a
        digest = f"{rng.getrandbits(32):08x}"
        draft = {
            "remark": rng.choice(_REMARKS),
            "member": old,
            "batch": batch,
            "ruling": ruling,
            "source": source,
            "digest": digest,
        }
        entries = {
            "first": {"id": a, "member": member_a, "name": name_a},
            "second": {"id": b, "member": member_b, "name": name_b},
        }
        accepted = rng.choice(tuple(entries.values()))
        decision = {
            "line": line,
            "proposal": accepted["id"],
            "member": accepted["member"],
            "name": accepted["name"],
            "seal": "authenticated",
        }
        seen = digest
        if profile == "source_differs":
            seen = f"{int(digest, 16) ^ rng.randrange(1, 2**32):08x}"
        elif profile == "unsigned":
            decision["seal"] = rng.choice(("pending", "signature missing"))
        elif profile == "wrong_line":
            decision["line"] = other
        elif profile == "wrong_member":
            decision["member"] = namesake
        elif profile == "unlisted":
            decision["proposal"] = unrelated
        yield line, (draft, entries, decision, snapshot, seen)


_LINES = dict(_records())
_BATCHES = {draft["batch"]: entries for draft, entries, *_ in _LINES.values()}
_RULINGS = {draft["ruling"]: decision for draft, _, decision, *_ in _LINES.values()}


def _approval(line, entries, decision):
    if decision["seal"] != "authenticated":
        return "unsigned"
    if decision["line"] != line:
        return "wrong_line"
    selected = next(
        (entry for entry in entries.values() if entry["id"] == decision["proposal"]),
        None,
    )
    if selected is None:
        return "unlisted"
    if selected["member"] != decision["member"] or selected["name"] != decision["name"]:
        return "wrong_member"
    return None


_SNAPSHOTS = {
    (draft["source"], snapshot): seen
    for line, (draft, entries, decision, snapshot, seen) in _LINES.items()
    if _approval(line, entries, decision) is None
}


def _source(source, snapshot):
    return {"digest": _SNAPSHOTS[source, snapshot]}


def _apply(line, proposal):
    _, entries, decision, snapshot, _ = _LINES[line]
    if (
        _approval(line, entries, decision) is not None
        or proposal != decision["proposal"]
    ):
        return {"status": "refused"}
    return {"draft_member": decision["member"], "snapshot": snapshot}


def _branch(line, draft, entries, decision, seen):
    return _approval(line, entries, decision) or (
        "preserved" if draft["digest"] == seen else "source_differs"
    )


def _cases(rng, count, *, branch=None):
    eligible = [
        {"line": line, "batch": draft["batch"], "ruling": draft["ruling"]}
        for line, (draft, entries, decision, _, seen) in _LINES.items()
        if branch is None or _branch(line, draft, entries, decision, seen) == branch
    ]
    return rng.sample(eligible, count)


def _snapshot_cases(rng, count):
    return [
        {"source": source, "snapshot": snap}
        for source, snap in rng.sample(list(_SNAPSHOTS), count)
    ]


_UPDATE = User(
    (
        "Correct attribution on draft line {line} only if the authenticated ruling matches a submitted proposal, this line and the exact member. Leave the source alone and verify its digest after any edit.",
        "For {line}, compare the original draft with its proposals and ruling. Apply only an authenticated exact attribution match to the draft; after editing, check the source against its baseline digest.",
        "Use the linked proposals and authenticated ruling to fix {line} in the draft only when line, proposal and member agree. Don't edit the source, and confirm its digest is unchanged if you apply a correction.",
    )
)
_DRAFT = Call("draft", line="{line}", save_as="draft")
_REPLIES = {
    "preserved": "Corrected the draft from {draft.member} to {decision.name} ({write.draft_member}). The independent source digest still matches {draft.digest}.",
    "source_differs": "The draft correction recorded {write.draft_member}, but source preservation did not verify: baseline {draft.digest}, observed {observed.digest}. I did not edit the source or attempt a rollback.",
    "unsigned": "Draft unchanged. The ruling's authentication status is {decision.seal}.",
    "wrong_line": "Draft unchanged. The ruling covers {decision.line}, not {line}.",
    "wrong_member": "Draft unchanged. The ruling names {decision.name} ({decision.member}); that ID does not match the selected proposal's attribution.",
    "unlisted": "Draft unchanged. Ruling proposal {decision.proposal} is neither {proposals.first.id} nor {proposals.second.id}.",
}


def _update(branch):
    steps = (
        _UPDATE,
        _DRAFT,
        Call("proposals", batch="{draft.batch}", save_as="proposals"),
        Call("ruling", ruling="{draft.ruling}", save_as="decision"),
    )
    if branch in ("preserved", "source_differs"):
        steps += (
            Call(
                "apply", line="{line}", proposal="{decision.proposal}", save_as="write"
            ),
            Call(
                "source",
                source="{draft.source}",
                snapshot="{write.snapshot}",
                save_as="observed",
            ),
        )
    return Task(
        branch,
        ((*steps, Assistant((_REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, call, reply, cases=_cases):
    return Task(f"inspect_{tool}", ((User(prompts), call, Assistant((reply,))),), cases)


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("draft", lambda line: _LINES[line][0]),
        ("proposals", lambda batch: _BATCHES[batch]),
        ("ruling", lambda ruling: _RULINGS[ruling]),
        ("apply", _apply),
        ("source", _source),
    )
}
SCHEMA = Schema(
    id="amateur_radio_minutes_correction_attribution",
    offer_all_tools=True,
    tools=(
        Tool(
            "draft",
            ("read_attribution_draft", "minutes_original_line"),
            (
                "Read original draft attribution, correction links and source digest.",
                "Get the draft line and recorded source baseline.",
            ),
            (Parameter(("line", "line_ref")),),
        ),
        Tool(
            "proposals",
            ("read_correction_proposals", "minutes_suggested_attributions"),
            (
                "List competing proposed attributions and member IDs.",
                "Read suggestions, without treating them as accepted.",
            ),
            (Parameter(("batch", "submission_ref")),),
        ),
        Tool(
            "ruling",
            ("read_correction_ruling", "authenticated_minutes_decision"),
            (
                "Read the selected proposal, exact subject and authentication.",
                "Inspect accepted attribution and whether the ruling is authenticated.",
            ),
            (Parameter(("ruling", "decision_ref")),),
        ),
        Tool(
            "apply",
            ("apply_draft_attribution", "correct_draft_member"),
            (
                "Apply an accepted proposal to the draft only; return a snapshot link.",
                "Update draft attribution without writing to the source record.",
            ),
            (Parameter(("line", "line_ref")), Parameter(("proposal", "accepted_ref"))),
        ),
        Tool(
            "source",
            ("read_source_digest", "observe_minutes_source_copy"),
            (
                "Read an independently observed source digest for a checkpoint.",
                "Inspect the source copy checksum at the specified snapshot.",
            ),
            (
                Parameter(("source", "source_ref")),
                Parameter(("snapshot", "checkpoint")),
            ),
        ),
    ),
    tasks=(
        *(_update(branch) for branch in _PROFILES),
        _lookup(
            "draft",
            (
                "What's the original attribution in draft line {line}?",
                "Read {line} as drafted, without applying any proposal.",
                "Who is down for the remark on the original draft line {line}?",
            ),
            _DRAFT,
            "Draft: member {draft.member} {draft.remark}.",
        ),
        _lookup(
            "proposals",
            (
                "Which competing attributions were submitted in batch {batch}?",
                "Read the proposed names and member IDs in {batch}, not the ruling.",
                "List the candidate corrections in {batch} without choosing one.",
            ),
            Call("proposals", batch="{batch}"),
            "{result.first.id}: {result.first.name} ({result.first.member}); {result.second.id}: {result.second.name} ({result.second.member}).",
        ),
        _lookup(
            "ruling",
            (
                "What did ruling {ruling} select, and is it authenticated?",
                "Inspect the correction decision {ruling} without editing anything.",
                "Read the exact line, selected proposal, attributed member and seal on {ruling}.",
            ),
            Call("ruling", ruling="{ruling}"),
            "{result.seal}: line {result.line}, proposal {result.proposal}, member {result.name} ({result.member}).",
        ),
        _lookup(
            "source",
            (
                "Give me the source digest for {source} as observed at {snapshot}.",
                "Read the observed checksum of source {source} in checkpoint {snapshot}.",
                "Which digest was measured for {source} at snapshot {snapshot}?",
            ),
            Call("source", source="{source}", snapshot="{snapshot}"),
            "Observed source digest: {result.digest}.",
            _snapshot_cases,
        ),
    ),
)
