"""Apply a signed button group split without changing secondary memberships."""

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
    rng = Random(778622)
    records = {}
    for number in rng.sample(range(1200, 9800), 420):
        source, left, right, other, extra = rng.sample(
            ("A", "D", "F", "H", "J", "M", "R", "T"), 5
        )
        tags = rng.sample(list("bcdefghknpqs"), rng.randint(4, 5))
        left_tags, right_tags, unresolved = tags[:2], tags[2:-1], tags[-1]
        secondary = [rng.choice(tags), rng.choice([tag for tag in "uvwx"])]
        baseline = {
            source: tags,
            other: secondary,
            extra: [secondary[0], rng.choice(tags)],
        }
        baseline[extra] = sorted(set(baseline[extra]))
        expected = {
            source: [unresolved],
            left: left_tags,
            right: right_tags,
            other: secondary,
            extra: baseline[extra],
        }
        export = {group: list(members) for group, members in expected.items()}
        fault = rng.choice(("none", "none", "drop link", "move unresolved"))
        if fault == "drop link":
            export[other].remove(secondary[0])
        elif fault == "move unresolved":
            export[source].remove(unresolved)
            export[left].append(unresolved)
        status = rng.choice(("ready", "ready", "ready", "draft", "stale", "incomplete"))
        revision = rng.randint(2, 35)
        order = {
            "order": f"S{rng.randint(100, 999)}",
            "signed": status != "draft",
            "revision": revision - (status == "stale"),
            "source": source,
            "children": _shown({left: left_tags, right: right_tags}),
            "keep_unresolved": "" if status == "incomplete" else unresolved,
        }
        records[f"K{number}"] = (order, revision, baseline, expected, export)
    return records


def _shown(groups):
    return {group: "".join(sorted(members)) for group, members in groups.items()}


RECORDS = _records()


def _order(file):
    return RECORDS[file][0]


def _membership(file):
    _, revision, baseline, _, _ = RECORDS[file]
    return {"revision": revision, "groups": _shown(baseline)}


def _block(file):
    order, revision, baseline, _, _ = RECORDS[file]
    if not order["signed"]:
        return "draft"
    if order["revision"] != revision:
        return "stale"
    planned = "".join(order["children"].values()) + order["keep_unresolved"]
    return (
        "incomplete" if sorted(planned) != sorted(baseline[order["source"]]) else None
    )


def _revise(file, order_id, revision):
    order, live_revision, *_ = RECORDS[file]
    if (
        order_id != order["order"]
        or revision != str(live_revision)
        or _block(file) is not None
    ):
        return {"status": "refused"}
    return {"written_revision": live_revision + 1}


def _export(file, revision):
    _, baseline_revision, baseline, _, post_export = RECORDS[file]
    if revision == str(baseline_revision + 1) and _block(file) is None:
        return {"groups": _shown(post_export)}
    if revision == str(baseline_revision):
        return {"groups": _shown(baseline)}
    return {"status": "unavailable"}


def _group(file, group):
    return {"members": _shown(RECORDS[file][2]).get(group, "not on baseline")}


def _links(groups):
    return {(group, tag) for group, members in groups.items() for tag in members}


def _state(file):
    blocked = _block(file)
    if blocked is not None:
        return blocked
    _, _, _, expected, exported = RECORDS[file]
    return "verified" if _links(expected) == _links(exported) else "diverged"


def _link_list(links):
    return ", ".join(f"{group}/{tag}" for group, tag in sorted(links)) or "none"


def _cases(rng, count, *, branch=None):
    pool = [file for file in RECORDS if branch is None or _state(file) == branch]
    for file in rng.choices(pool, k=count):
        _, revision, baseline, expected, exported = RECORDS[file]
        before, after, seen = map(_links, (baseline, expected, exported))
        yield {
            "file": file,
            "group": rng.choice(list(baseline)),
            "revision": str(revision),
            "objects": len({tag for _, tag in after}),
            "before": len(before),
            "after": len(after),
            "seen_objects": len({tag for _, tag in seen}),
            "seen_links": len(seen),
            "missing": _link_list(after - seen),
            "unexpected": _link_list(seen - after),
        }


SPLIT = User(
    (
        "Apply the filed split for {file} only if signed, current and complete. Preserve other links and unresolved placement. Check the export and report unique objects separately from links.",
        "For {file}, carry out the documented group split if authorized and covered. Leave unresolved tags at source and keep secondary memberships. Compare the export with the intended links and count both objects and links.",
        "Revise {file} using its signed split order only if it matches the current full source roster. No other group edits or guesses. Verify the membership export and distinguish objects from link totals.",
    )
)


def _split(branch, answer):
    steps = (
        SPLIT,
        Call("order", file="{file}", save_as="order"),
        Call("membership", file="{file}", save_as="before_export"),
    )
    if branch in ("verified", "diverged"):
        steps += (
            Call(
                "revise",
                file="{file}",
                order_id="{order.order}",
                revision="{before_export.revision}",
                save_as="receipt",
            ),
            Call(
                "export",
                file="{file}",
                revision="{receipt.written_revision}",
                save_as="after_export",
            ),
        )
        answer = (
            "Wrote revision {receipt.written_revision}. Expected {objects} unique objects and {after} links; "
            "{order.keep_unresolved} should stay in {order.source}. " + answer
        )
    return Task(
        branch, ((*steps, Assistant((answer,))),), partial(_cases, branch=branch)
    )


def _read(tool, prompts, answer, **arguments):
    return Task(
        f"read_{tool}",
        (
            (
                User(prompts),
                Call(tool, file="{file}", **arguments),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


FILE = Parameter(("file", "cabinet_record"))
REVISION = Parameter(("revision", "revision_number"))
SCHEMA = Schema(
    id="museum_button_collection_group_membership_revision",
    offer_all_tools=True,
    tools=(
        Tool(
            "order",
            ("filed_split_order", "read_group_directive"),
            (
                "Read signature, source revision and intended split by object tag.",
                "Find authority, child groups and tags to keep at source.",
            ),
            (FILE,),
        ),
        Tool(
            "membership",
            ("current_group_links", "read_membership_ledger"),
            (
                "Read live revision and links, one-letter tags grouped by code.",
                "Show current memberships by group and the ledger revision.",
            ),
            (FILE,),
        ),
        Tool(
            "revise",
            ("apply_documented_split", "post_membership_revision"),
            (
                "Apply the filed order at the confirmed revision; change only its source group links.",
                "Commit one signed split by order ID and expected live revision.",
            ),
            (FILE, Parameter(("order_id", "signed_order")), REVISION),
        ),
        Tool(
            "export",
            ("read_revision_export", "replica_membership_links"),
            (
                "Read independently exported group links for a revision.",
                "Get the reporting copy's actual object links at the named revision.",
            ),
            (FILE, REVISION),
        ),
        Tool(
            "group",
            ("read_group_card", "baseline_group_members"),
            (
                "Read one group's baseline member tags, not its child groups.",
                "Look up member tags for one group on the baseline.",
            ),
            (FILE, Parameter(("group", "group_code"))),
        ),
    ),
    tasks=(
        _split(
            "verified",
            "The export matches all expected links, including the secondary memberships.",
        ),
        _split(
            "diverged",
            "Export: {seen_objects} objects, {seen_links} links. Missing {missing}; unexpected {unexpected} (group/tag). Not verified.",
        ),
        _split("draft", "No revision written: order {order.order} is unsigned."),
        _split(
            "stale",
            "No revision written: the order is for {order.revision}, but the ledger is at {before_export.revision}.",
        ),
        _split(
            "incomplete",
            "No revision written: the order doesn't account for every tag in source group {order.source}. I won't guess missing placements.",
        ),
        _read(
            "order",
            (
                "Summarize the filed split order for {file}; don't apply it.",
                "What split and source revision does {file}'s directive specify? Read only.",
                "For {file}, transcribe the proposed split, its signature and any unresolved placement.",
            ),
            "Order {result.order}: signed={result.signed}, revision {result.revision}, source {result.source}, children {result.children}, keep at source: {result.keep_unresolved}.",
        ),
        _read(
            "membership",
            (
                "Count unique buttons and existing group memberships in the ledger for {file}.",
                "Before any edit to {file}, how many objects and links does the live ledger have?",
                "For {file}, count each tag once as an object but once per group as a current membership.",
            ),
            "Revision {result.revision}: {objects} unique objects and {before} group memberships.",
        ),
        _read(
            "group",
            (
                "Which object tags are on the baseline card for group {group} in {file}?",
                "Read group {group}'s original membership in {file}, not all linked groups.",
                "For {file}, list only the baseline members of group {group}.",
            ),
            "Group {group} baseline member tags: {result.members}.",
            group="{group}",
        ),
        _read(
            "export",
            (
                "Read the exported group links in {file} at revision {revision}.",
                "For {file} / {revision}, show what the reporting copy lists; make no edits.",
                "Fetch the replica memberships for revision {revision} of {file}, not a split proposal.",
            ),
            "Exported memberships: {result.groups}.",
            revision="{revision}",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("order", _order),
        ("membership", _membership),
        ("revise", _revise),
        ("export", _export),
        ("group", _group),
    )
}
