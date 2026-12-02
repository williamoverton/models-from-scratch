"""Compare witnessed ornament repeats only inside a registered border window."""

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


BRANCHES = ("no_alignment", "unreadable", "different", "compatible")
MARKS = ("dot", "leaf", "ring", "bud", "cross", "shell")


def _records():
    rng = Random(75815)
    keys = iter(rng.sample(range(1000, 10000), len(BRANCHES) * 224))
    records = {}
    for branch in BRANCHES:
        for _ in range(224):
            left, right = rng.sample(MARKS, 2)
            window = f"{left} to {right}"
            start_a, start_b = rng.randrange(2, 7), rng.randrange(2, 7)
            size = rng.randrange(2, 5)
            second_slots = (start_b, start_b + size - 1)
            if rng.choice((True, False)):
                second_slots = second_slots[::-1]
            first = rng.choices(MARKS, k=size)
            second = first.copy()
            if branch == "different":
                i = rng.randrange(size)
                second[i] = rng.choice([mark for mark in MARKS if mark != first[i]])
            alignment = (
                {
                    "status": rng.choice(
                        ("only one shared anchor", "ambiguous repeat offset")
                    )
                }
                if branch == "no_alignment"
                else {
                    "window": window,
                    "first_slots": (start_a, start_a + size - 1),
                    "second_slots": second_slots,
                }
            )
            witnesses = {
                "first": first,
                "second": second if second_slots[0] < second_slots[1] else second[::-1],
            }
            if branch in ("unreadable", "no_alignment"):
                witnesses = {
                    "status": (
                        "no registered window"
                        if branch == "no_alignment"
                        else rng.choice(
                            (
                                "second rubbing torn",
                                "first rubbing smudged",
                                "ink gap on second",
                            )
                        )
                    )
                }
            records[f"BR-{next(keys)}"] = {
                "alignment": alignment,
                "witnesses": witnesses,
                "coverage": {
                    "first": rng.choice(
                        ("corner missing", "left end cropped", "right end lost")
                    ),
                    "second": rng.choice(
                        ("middle only", "ends preserved", "upper edge clipped")
                    ),
                },
                "assessment": rng.choice(
                    (
                        "unassessed",
                        "earlier similarity note, no identity claim",
                        "full identity not cataloged",
                    )
                ),
            }
    return records


RECORDS = _records()


def _alignment(ref):
    return RECORDS[ref]["alignment"]


def _witnesses(ref, window):
    mapping = _alignment(ref)
    if mapping.get("window") != window:
        return {"status": "no such registered window"}
    readings = RECORDS[ref]["witnesses"]
    if "status" in readings:
        return readings
    start, end = mapping["second_slots"]
    second = readings["second"] if start < end else readings["second"][::-1]
    return {"first": "/".join(readings["first"]), "second": "/".join(second)}


def _coverage(ref):
    return RECORDS[ref]["coverage"]


def _assessment(ref):
    return {"current": RECORDS[ref]["assessment"]}


def _branch(ref):
    mapping = _alignment(ref)
    if "status" in mapping:
        return "no_alignment"
    readings = _witnesses(ref, mapping["window"])
    if "status" in readings:
        return "unreadable"
    return "compatible" if readings["first"] == readings["second"] else "different"


def _record(ref, window):
    if _branch(ref) != "compatible" or window != _alignment(ref)["window"]:
        return {"status": "refused"}
    return {"local_compatibility": window}


def _cases(rng, count, *, branch=None):
    refs = [ref for ref in RECORDS if branch is None or _branch(ref) == branch]
    yield from ({"ref": ref} for ref in rng.sample(refs, count))


REQUEST = User(
    (
        "For {ref}, record local repeat compatibility only if both rubbings actually show the same motifs in a registered overlap. No full-border attribution.",
        "Check the shared border window on {ref}. Write a compatibility note for that window only if the independent readings agree; don't claim identity.",
        "Can you add a local match to {ref}? Require an unambiguous overlap and matching witnessed motifs within it. Leave the whole border unclassified.",
    )
)


def _review(branch, reply):
    trace = [REQUEST, Call("alignment", ref="{ref}", save_as="mapping")]
    if branch != "no_alignment":
        trace.append(
            Call("witnesses", ref="{ref}", window="{mapping.window}", save_as="seen")
        )
    if branch == "compatible":
        trace.append(Call("record", ref="{ref}", window="{mapping.window}"))
    return Task(
        branch, ((*trace, Assistant((reply,))),), partial(_cases, branch=branch)
    )


def _read(task, tool, prompts, reply):
    return Task(
        task, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


REF = Parameter(("ref", "pair_key"))
WINDOW = Parameter(("window", "anchor_span"))
SCHEMA = Schema(
    id="tile_rubbing_partial_border_repeat_compatibility",
    offer_all_tools=True,
    tools=(
        Tool(
            "alignment",
            ("read_border_registration", "find_joint_window"),
            (
                "Get the shared anchor window and aligned slot ranges.",
                "Read the pair's border alignment or why no unique overlap is registered.",
            ),
            (REF,),
        ),
        Tool(
            "witnesses",
            ("read_window_witnesses", "get_aligned_repeat_readings"),
            (
                "Get independent motif sequences for the same registered window.",
                "Read actual motifs in shared anchor order, or a legibility problem.",
            ),
            (REF, WINDOW),
        ),
        Tool(
            "coverage",
            ("inspect_border_extent", "read_strip_coverage"),
            (
                "Report which parts of each full strip survive.",
                "Check completeness of the two original border records.",
            ),
            (REF,),
        ),
        Tool(
            "assessment",
            ("read_border_assessment", "lookup_existing_attribution"),
            (
                "Read the catalog's current pair assessment.",
                "Find existing border attribution without reclassifying.",
            ),
            (REF,),
        ),
        Tool(
            "record",
            ("record_local_repeat_match", "file_window_compatibility"),
            (
                "Record a match just within the witnessed window.",
                "Save a local compatibility note, not a full-border attribution.",
            ),
            (REF, WINDOW),
        ),
    ),
    tasks=(
        _review(
            "no_alignment",
            "No reliable shared window: {mapping.status}. I didn't compare unaligned marks or record compatibility.",
        ),
        _review(
            "unreadable",
            "The {mapping.window} window aligns, but it's not witnessed on both: {seen.status}. No compatibility note was added.",
        ),
        _review(
            "different",
            "Inside {mapping.window}, the readings differ: {seen.first} versus {seen.second}. I didn't record a match, and this says nothing about the rest.",
        ),
        _review(
            "compatible",
            "Both readings show {seen.first}. I recorded compatibility for {result.local_compatibility} only, not full-border identity.",
        ),
        _read(
            "full_extent",
            "coverage",
            (
                "Do the surviving rubbings on {ref} even cover both complete borders? Check extent before considering full identity.",
                "What remains of each original strip for {ref}? I need to know whether a full-border comparison is possible.",
                "Look up strip coverage for {ref}; don't extrapolate from any shared repeat.",
            ),
            "First rubbing: {result.first}; second: {result.second}. These records don't cover both complete strips.",
        ),
        _read(
            "catalog_assessment",
            "assessment",
            (
                "What did the existing catalog assessment say about {ref}? Don't compare or amend it.",
                "Read the current attribution note for {ref}, nothing new.",
                "Pull the catalog's pair-assessment status for {ref}. Keep the record unchanged.",
            ),
            "Current assessment: {result.current}.",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("alignment", _alignment),
        ("witnesses", _witnesses),
        ("coverage", _coverage),
        ("assessment", _assessment),
        ("record", _record),
    )
}
