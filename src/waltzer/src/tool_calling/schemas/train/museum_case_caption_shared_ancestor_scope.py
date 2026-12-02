"""Keep group-level caption evidence separate from evidence for individual objects."""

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
    rng = Random(68147)
    records = {}
    for serial, number in enumerate(rng.sample(range(1000, 9999), 1400)):
        group, other, first, second, extra, stale = rng.sample(range(10, 99), 6)
        group, other = f"G{group}", f"G{other}"
        first, second, extra, stale = (f"A{n}" for n in (first, second, extra, stale))
        kind, first_parent, second_parent, note_second = (
            ("group", group, group, second),
            ("objects", group, group, second),
            ("group", group, other, second),
            ("unsigned", group, group, second),
            ("objects", group, other, second),
            ("group", group, group, second),
            ("objects", other, group, second),
            ("group", group, group, stale),
        )[serial % 8]
        records[f"M{number}"] = {
            "group": group,
            "first": first,
            "second": second,
            "extra": extra,
            "kind": kind,
            "first_parent": first_parent,
            "second_parent": second_parent,
            "note_second": note_second,
            "caption": rng.choice(
                (
                    "Shown together in 1936",
                    "From the teaching loan",
                    "Displayed at the opening",
                    "On the east bench in 1952",
                    "Selected for the study series",
                )
            ),
            "existing": rng.choice(
                ("none", "Gallery opening", "Study collection", "On loan")
            ),
        }
    return records


RECORDS = _records()


def _note(case_ref):
    row = RECORDS[case_ref]
    if row["kind"] == "unsigned":
        return {"status": "unsigned", "scope": "not established"}
    group = row["kind"] == "group"
    anchors = f"{row['first']},{row['note_second']}"
    return {
        "status": "signed",
        "scope": row["kind"],
        "ancestor": row["group"],
        "anchors": anchors,
        "subjects": row["group"] if group else anchors,
        "text": row["caption"],
    }


def _tree(case_ref):
    row = RECORDS[case_ref]
    return {
        "first": row["first"],
        "second": row["second"],
        "first_parent": row["first_parent"],
        "second_parent": row["second_parent"],
        "other_member": f"{row['extra']} in {row['group']}",
    }


def _existing(case_ref):
    return {
        "group": RECORDS[case_ref]["group"],
        "caption": RECORDS[case_ref]["existing"],
    }


def _scope(case_ref):
    note = _note(case_ref)
    if note["status"] != "signed":
        return "unsigned"
    tree = _tree(case_ref)
    if set(note["anchors"].split(",")) != {tree["first"], tree["second"]}:
        return "stale"
    if note["ancestor"] != tree["first_parent"]:
        return "first_moved"
    if note["ancestor"] != tree["second_parent"]:
        return "second_moved"
    return note["scope"]


def _assign(case_ref, targets):
    if (
        _scope(case_ref) not in ("group", "objects")
        or targets != _note(case_ref)["subjects"]
    ):
        return {"status": "refused"}
    return {"assigned": targets, "children_inherit": False}


def _rule(case_ref):
    return {
        "rule": "A signed group claim stays on the group. Object claims go only on the signed objects."
    }


def _cases(rng, count, *, branch=None):
    pool = [key for key in RECORDS if branch is None or _scope(key) == branch]
    yield from ({"case_ref": key} for key in rng.sample(pool, count))


ASSIGN = User(
    (
        "For {case_ref}, assign the historical caption only where the signed note and current hierarchy support it. No inherited claims.",
        "Check note and hierarchy for {case_ref}; file its caption at the supported scope, otherwise leave it alone.",
        "Apply the historical wording for {case_ref} only if signed scope fits the current tree. Don't cascade it.",
    )
)


def _placement(branch, response):
    trace = (ASSIGN, Call("note", case_ref="{case_ref}", save_as="note"))
    if branch != "unsigned":
        trace += (Call("tree", case_ref="{case_ref}", save_as="tree"),)
    if branch in ("group", "objects"):
        trace += (Call("assign", case_ref="{case_ref}", targets="{note.subjects}"),)
    return Task(
        branch, ((*trace, Assistant((response,))),), partial(_cases, branch=branch)
    )


def _read(task, tool, prompts, response):
    return Task(
        task,
        ((User(prompts), Call(tool, case_ref="{case_ref}"), Assistant((response,))),),
        _cases,
    )


REF = Parameter(("case_ref", "case_id"))
SCHEMA = Schema(
    "museum_case_caption_shared_ancestor_scope",
    (
        Tool(
            "note",
            ("read_caption_note", "open_signed_label"),
            ("Read archived scope and wording.", "Open historical caption evidence."),
            (REF,),
        ),
        Tool(
            "tree",
            ("read_case_tree", "list_case_parents"),
            ("Read current object parents.", "Inspect live exhibit hierarchy."),
            (REF,),
        ),
        Tool(
            "existing",
            ("read_group_caption", "view_present_label"),
            ("Read the current group caption.", "Show wording already on the group."),
            (REF,),
        ),
        Tool(
            "assign",
            ("assign_caption", "file_history_label"),
            (
                "Assign archived wording to exact targets.",
                "File the note at listed targets only.",
            ),
            (REF, Parameter(("targets", "subject_ids"))),
        ),
        Tool(
            "rule",
            ("read_scope_policy", "caption_inheritance_rule"),
            ("Read inheritance policy.", "Check group versus object caption rules."),
            (REF,),
        ),
    ),
    (
        _placement(
            "group",
            "Assigned to group {result.assigned} only. No object inherited the claim.",
        ),
        _placement(
            "objects",
            "Assigned only to objects {result.assigned}; the group and other members were not changed.",
        ),
        _placement(
            "first_moved",
            "The note ties both anchors to {note.ancestor}, but {tree.first} is under {tree.first_parent} now. I left captions unchanged.",
        ),
        _placement(
            "second_moved",
            "The note ties both anchors to {note.ancestor}, but {tree.second} is under {tree.second_parent} now. I left captions unchanged.",
        ),
        _placement(
            "stale",
            "The signed anchors are {note.anchors}, but the current tree lists {tree.first},{tree.second}. I left captions unchanged.",
        ),
        _placement(
            "unsigned",
            "The note is unsigned, so its scope is unproved. No caption was assigned.",
        ),
        _read(
            "parents",
            "tree",
            (
                "Which groups currently contain the two objects in {case_ref}?",
                "Show the parent groups in {case_ref}, not the archive note.",
                "Read the live tree for {case_ref}; just report parentage.",
            ),
            "{result.first} belongs to {result.first_parent}, and {result.second} to {result.second_parent}.",
        ),
        _read(
            "current",
            "existing",
            (
                "What's already on the group label in {case_ref}?",
                "Read the current group caption for {case_ref}, no edits.",
                "For {case_ref}, show the displayed group wording rather than the proposed text.",
            ),
            "Group {result.group} has this caption entry: {result.caption}.",
        ),
        _read(
            "inheritance",
            "rule",
            (
                "Can I assume every member inherits a group caption in {case_ref}? Check policy.",
                "Look up the caption scope rules for {case_ref} without assigning anything.",
                "What do the rules say about carrying group captions down to objects in {case_ref}?",
            ),
            "{result.rule}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("note", _note),
        ("tree", _tree),
        ("existing", _existing),
        ("assign", _assign),
        ("rule", _rule),
    )
}
