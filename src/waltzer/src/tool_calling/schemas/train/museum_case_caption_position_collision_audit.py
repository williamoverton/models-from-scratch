"""Audit physical caption overlap without mistaking authorized sharing for a collision."""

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


STATES = ("shared", "collision", "gap", "seam", "missing", "unconfirmed")


def _records():
    rng = Random(53129)
    records = {}
    for index, key in enumerate(rng.sample(range(1000, 9999), 1200)):
        state = STATES[index % len(STATES)]
        closed = rng.choice((True, False)) if state != "seam" else False
        start = rng.randrange(1, 31)
        end = start + rng.randint(2, 6)
        offset = {"gap": rng.randint(1, 4) + closed, "seam": 0}.get(
            state, rng.randint(-1, int(closed) - 1)
        )
        next_start = end + offset if state != "missing" else None
        next_end = next_start + rng.randint(2, 5) if next_start is not None else None
        a, b, c = rng.sample(range(100, 999), 3)
        subjects = (f"A{a}", f"A{b}")
        second_subjects = subjects[::-1]
        alternate_subjects = (f"A{a}", f"A{c}")
        approved_subjects = subjects
        c1, c2 = (f"C{n}" for n in rng.sample(range(10, 100), 2))
        captions = (c1, c1)
        approved_caption = c1
        approval = rng.choice(("signed", "unrecorded"))
        if state == "collision":
            conflict = rng.choice(
                ("subjects", "entry_caption", "permit_caption", "scope", "denied")
            )
            approval = "denied" if conflict == "denied" else "signed"
            if conflict == "subjects":
                second_subjects = alternate_subjects
            elif conflict == "entry_caption":
                captions = (c1, c2)
            elif conflict == "permit_caption":
                approved_caption = c2
            elif conflict == "scope":
                approved_subjects = alternate_subjects
        elif state == "shared":
            approval = "signed"
        elif state == "unconfirmed":
            approval = "unrecorded"
        records[f"S{key}"] = (
            closed,
            start,
            end,
            next_start,
            next_end,
            subjects,
            second_subjects,
            captions,
            (approval, approved_caption, approved_subjects),
        )
    return records


RECORDS = _records()


def _slots(ref):
    _, start, end, next_start, next_end, *_ = RECORDS[ref]
    if next_start is None:
        return {"first": f"{start}–{end}", "second": "not surveyed"}
    return {"first": f"{start}–{end}", "second": f"{next_start}–{next_end}"}


def _convention(ref):
    closed = RECORDS[ref][0]
    return {"end": "inclusive" if closed else "exclusive", "unit": "integer slots"}


def _subjects(ref):
    _, _, _, _, _, first, second, _, _ = RECORDS[ref]
    return {"first": ",".join(first), "second": ",".join(second)}


def _approval(ref):
    status, caption, ids = RECORDS[ref][-1]
    if status != "signed":
        return {"approval": status}
    return {
        "approval": status,
        "caption": caption,
        "allowed_subjects": ",".join(sorted(ids)),
    }


def _entries(ref):
    first, second = RECORDS[ref][-2]
    return {"first_caption": first, "second_caption": second}


def _finding(ref):
    closed, _, end, next_start, _, first, second, captions, permit = RECORDS[ref]
    if next_start is None:
        return "missing", None
    delta = next_start - end - closed
    if delta > 0:
        return "gap", delta
    if delta == 0:
        return "seam", None
    status, approved_caption, approved_subjects = permit
    if set(first) != set(second) or captions[0] != captions[1] or status == "denied":
        return "collision", None
    if status == "unrecorded":
        return "unconfirmed", None
    covered = captions[0] == approved_caption and set(first) == set(approved_subjects)
    return ("shared" if covered else "collision"), None


def _cases(rng, count, *, branch=None):
    pool = [ref for ref in RECORDS if branch is None or _finding(ref)[0] == branch]
    yield from (
        {"ref": ref, "gap_count": _finding(ref)[1]} for ref in rng.sample(pool, count)
    )


AUDIT = User(
    (
        "Audit both caption placements in {ref}: check actual slot overlap, subject identity and any shared-caption approval. Report gaps only where evidenced.",
        "For {ref}, tell me whether the caption slots collide, legitimately share space or leave a gap. Use the local endpoint rule and exact subjects. No changes.",
        "Check the two caption entries in {ref} for overlap or unused space. Don't treat an overlap as authorized unless the subject and approval records support it.",
    )
)


def _audit(branch, answer):
    trace = (AUDIT, Call("slots", ref="{ref}", save_as="slots"))
    if branch != "missing":
        trace += (Call("convention", ref="{ref}", save_as="rule"),)
    if branch in ("shared", "collision", "unconfirmed"):
        trace += (
            Call("entries", ref="{ref}", save_as="entries"),
            Call("subjects", ref="{ref}", save_as="subjects"),
            Call("approval", ref="{ref}", save_as="approval"),
        )
    return Task(
        branch, ((*trace, Assistant((answer,))),), partial(_cases, branch=branch)
    )


def _read(name, tool, prompts, answer):
    return Task(
        name, ((User(prompts), Call(tool, ref="{ref}"), Assistant((answer,))),), _cases
    )


REF = Parameter(("ref", "case_id"))
SCHEMA = Schema(
    "museum_case_caption_position_collision_audit",
    (
        Tool(
            "slots",
            ("read_slot_survey", "measured_caption_spans"),
            (
                "Read measured endpoints for both entries.",
                "Look up physical caption spans.",
            ),
            (REF,),
        ),
        Tool(
            "convention",
            ("read_slot_convention", "caption_endpoint_rule"),
            (
                "Read whether the last numbered slot is included.",
                "Look up the local interval convention.",
            ),
            (REF,),
        ),
        Tool(
            "subjects",
            ("read_slot_subjects", "caption_subject_ids"),
            (
                "Read exact accession sets for both entries.",
                "Look up the objects each entry captions.",
            ),
            (REF,),
        ),
        Tool(
            "approval",
            ("read_sharing_approval", "shared_caption_permit"),
            (
                "Read authorization for a shared caption and its scope.",
                "Find the signed sharing decision, if any.",
            ),
            (REF,),
        ),
        Tool(
            "entries",
            ("read_caption_index", "caption_ids_at_slots"),
            (
                "Read the caption ID at each entry.",
                "Look up the two registered captions.",
            ),
            (REF,),
        ),
    ),
    (
        _audit(
            "shared",
            "The spans overlap, but both entries use caption {approval.caption} and only the approved subjects ({approval.allowed_subjects}). This is authorized sharing.",
        ),
        _audit(
            "collision",
            "This is a collision: {entries.first_caption} ({subjects.first}) and {entries.second_caption} ({subjects.second}) overlap but are not both covered by one shared-caption approval.",
        ),
        _audit(
            "gap",
            "The two spans don't overlap. With {rule.end} end slots there are {gap_count} unused slots between these two surveyed captions.",
        ),
        _audit(
            "seam",
            "The spans meet without overlap or unused slots between them under the {rule.end} end convention.",
        ),
        _audit(
            "missing",
            "The second span wasn't surveyed. Neither an overlap nor an intervening gap can be established.",
        ),
        _audit(
            "unconfirmed",
            "The spans overlap and the subjects match exactly, but no sharing approval is recorded. The overlap isn't confirmed as authorized.",
        ),
        _read(
            "convention",
            "convention",
            (
                "Is the last slot counted in {ref}? Check the interval definition.",
                "Look up the endpoint convention for {ref} only.",
                "For {ref}, does a measured span include its end slot?",
            ),
            "The end is {result.end}; measurements use {result.unit}.",
        ),
        _read(
            "approval",
            "approval",
            (
                "Look up the sharing decision for {ref}, without auditing position.",
                "Is shared-caption use approved in {ref}? Consult the permit only.",
                "Show the sharing authorization record for {ref}; no edits.",
            ),
            "Sharing decision: {result}.",
        ),
        _read(
            "subjects",
            "subjects",
            (
                "Which accessions does each caption in {ref} refer to?",
                "List the exact accession sets for both entries in {ref}.",
                "For {ref}, check subject IDs only, not placement.",
            ),
            "The first entry covers {result.first}; the second covers {result.second}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("slots", _slots),
        ("convention", _convention),
        ("subjects", _subjects),
        ("approval", _approval),
        ("entries", _entries),
    )
}
