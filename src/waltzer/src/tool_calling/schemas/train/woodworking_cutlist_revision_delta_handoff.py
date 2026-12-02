"""Compare bounded cutlist revisions without inferring unsupported identity links."""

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


_BRANCHES = ("stable_ids", "documented_rename", "unmatched_ids", "filed_delta_conflict")


def _records():
    rng = Random(48275)
    refs = iter(rng.sample(range(1000, 9999), 8 * 240 * len(_BRANCHES)))
    branches = list(_BRANCHES) * 240
    rng.shuffle(branches)
    for branch in branches:
        handoff, before, after, crosswalk, stable, previous, proposed, other = (
            str(next(refs)) for _ in range(8)
        )
        scope, outside = rng.sample(("base", "case", "doors", "trim", "drawers"), 2)
        old, new = rng.sample(range(1, 9), 2)
        prior, latest = (rng.randint(1, 8) for _ in range(2))
        current = (
            previous if branch in ("stable_ids", "filed_delta_conflict") else proposed
        )
        before_rows = {scope: {stable: old, previous: prior}, outside: {other: old}}
        after_rows = {scope: {current: latest, stable: new}, outside: {other: new}}
        aliases = {previous: current} if branch == "documented_rename" else {}
        filed = [
            f"{stable}: {new - old + (1 if branch == 'filed_delta_conflict' else 0):+d}"
        ]
        if branch != "unmatched_ids":
            label = f"{previous}→{current}" if aliases else previous
            filed.append(f"{label}: {latest - prior:+d}")
        else:
            filed.append(f"unresolved: {previous}, {current}")
        status = rng.choice(
            ("Draft, no signoff", "Awaiting reviewer", "Review not started")
        )
        yield (
            handoff,
            (
                before,
                after,
                crosswalk,
                scope,
                outside,
                before_rows,
                after_rows,
                aliases,
                "; ".join(filed),
                status,
                branch,
            ),
        )


_HANDOFFS = dict(_records())
_PAIRS = {
    (record[0], record[1]): (record[5], record[6]) for record in _HANDOFFS.values()
}
_CROSSWALKS = {record[2]: record[7] for record in _HANDOFFS.values()}


def _index(handoff):
    before, after, crosswalk, scope, *_ = _HANDOFFS[handoff]
    return {"base": before, "current": after, "aliases": crosswalk, "section": scope}


def _format_rows(rows):
    return ", ".join(f"{part}: {quantity}" for part, quantity in rows.items())


def _rows(base, current, section):
    before, after = _PAIRS[base, current]
    return {
        "before": _format_rows(before[section]),
        "after": _format_rows(after[section]),
    }


def _aliases(crosswalk):
    aliases = _CROSSWALKS[crosswalk]
    return {
        "links": ", ".join(f"{left}→{right}" for left, right in aliases.items())
        or "No approved ID links"
    }


def _filed(handoff):
    return {"delta": _HANDOFFS[handoff][8]}


def _status(handoff):
    return {"signoff": _HANDOFFS[handoff][9]}


def _cases(rng, count, *, branch=None):
    eligible = [
        handoff
        for handoff, record in _HANDOFFS.items()
        if branch is None or record[-1] == branch
    ]
    for handoff in rng.sample(eligible, count):
        base, current, crosswalk, section, outside, before, after, aliases, *_ = (
            _HANDOFFS[handoff]
        )
        matched = []
        unresolved = []
        used = set()
        for original, qty in before[section].items():
            target = aliases.get(original, original)
            if target in after[section]:
                used.add(target)
                label = f"{original}→{target}" if target != original else original
                updated = after[section][target]
                matched.append(f"{label}: {qty}→{updated} ({updated - qty:+d})")
            else:
                unresolved.append(f"{original} (base)")
        unresolved.extend(
            f"{part} (current)" for part in after[section] if part not in used
        )
        yield {
            "handoff": handoff,
            "base": base,
            "current": current,
            "crosswalk": crosswalk,
            "outside": outside,
            "matched": "; ".join(matched),
            "unresolved": ", ".join(unresolved),
        }


_AUDIT = User(
    (
        "Check the filed quantity delta for handoff {handoff}. Use its pinned revisions and section, match stable or documented renamed IDs only, and report unresolved lines.",
        "For {handoff}, verify the filed delta from the two scoped cutlists. Use approved aliases only and flag IDs that don't match.",
        "Reconcile handoff {handoff}: recompute scoped changes from the pinned cutlists and approved ID links, then compare with the filed delta.",
    )
)
_INDEX = Call("index", handoff="{handoff}", save_as="index")
_FILED = Call("filed", handoff="{handoff}", save_as="filed")
_STATUS = Call("status", handoff="{handoff}", save_as="status")
_AUDIT_REPLIES = {
    "stable_ids": "{index.section} only: {matched}. Stable IDs match and the filed delta agrees.",
    "documented_rename": "{index.section} only: {matched}. Applied the approved ID link; the filed delta agrees.",
    "unmatched_ids": "{index.section} only: {matched}. The filed delta agrees on matched IDs; unresolved: {unresolved}. No approved link identifies them as the same part.",
    "filed_delta_conflict": "{index.section} only: {matched}. The filed delta says {filed.delta}, which conflicts with the cutlists.",
}

SIMULATIONS = {
    name: (direct_case, reader)
    for name, reader in (
        ("index", _index),
        ("rows", _rows),
        ("aliases", _aliases),
        ("filed", _filed),
        ("status", _status),
    )
}

_HANDOFF = Parameter(("handoff", "packet_ref"))
_BASE = Parameter(("base", "old_revision"))
_CURRENT = Parameter(("current", "new_revision"))
_SECTION = Parameter(("section", "cutlist_zone"))
_CROSSWALK = Parameter(("crosswalk", "alias_ref"))

SCHEMA = Schema(
    id="woodworking_cutlist_revision_delta_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("read_delta_scope", "read_handoff_pins"),
            (
                "Get the pinned revision pair, section and crosswalk.",
                "Read the scope and source refs for one handoff.",
            ),
            (_HANDOFF,),
        ),
        Tool(
            "rows",
            ("read_two_cutlists", "read_revision_pair_rows"),
            (
                "Read ID and quantity rows for two revisions in one section.",
                "Get before and after lines without pairing IDs.",
            ),
            (_BASE, _CURRENT, _SECTION),
        ),
        Tool(
            "aliases",
            ("read_approved_part_aliases", "read_id_crosswalk"),
            (
                "Read explicitly approved old-to-new ID links.",
                "Get documented part renames, if any.",
            ),
            (_CROSSWALK,),
        ),
        Tool(
            "filed",
            ("read_filed_cutlist_delta", "get_recorded_changes"),
            (
                "Read the existing quantity-change summary.",
                "Get filed changes, not a fresh comparison.",
            ),
            (_HANDOFF,),
        ),
        Tool(
            "status",
            ("read_handoff_signoff", "read_delta_review_status"),
            (
                "Read the signoff status without changing it.",
                "Get the handoff's recorded review state.",
            ),
            (_HANDOFF,),
        ),
    ),
    tasks=(
        *(
            Task(
                branch,
                (
                    (
                        _AUDIT,
                        _INDEX,
                        Call(
                            "rows",
                            base="{index.base}",
                            current="{index.current}",
                            section="{index.section}",
                            save_as="comparison",
                        ),
                        Call(
                            "aliases",
                            crosswalk="{index.aliases}",
                            save_as="approved_links",
                        ),
                        _FILED,
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, branch=branch),
            )
            for branch, reply in _AUDIT_REPLIES.items()
        ),
        Task(
            "other_section_rows",
            (
                (
                    User(
                        (
                            "Copy {outside} rows from revisions {base} and {current}. Keep the raw IDs and quantities; no handoff comparison.",
                            "In {outside}, what lines do {base} and {current} print? Show the two lists without merging them.",
                            "Read the old and new {outside} cutlists for {base} and {current}; don't infer part identity.",
                        )
                    ),
                    Call(
                        "rows", base="{base}", current="{current}", section="{outside}"
                    ),
                    Assistant(("Base: {result.before}. Current: {result.after}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_links",
            (
                (
                    User(
                        (
                            "Which old-to-new part links were approved in crosswalk {crosswalk}?",
                            "Read the part ID rename record {crosswalk}; no resemblance-based matching.",
                            "What exactly does approved alias list {crosswalk} say?",
                        )
                    ),
                    Call("aliases", crosswalk="{crosswalk}"),
                    Assistant(("{result.links}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_only",
            (
                (
                    User(
                        (
                            "Copy the filed quantity delta for {handoff} without checking it.",
                            "What does {handoff}'s existing change summary say? Don't rerun the comparison.",
                            "Retrieve the recorded delta for handoff {handoff}, as filed.",
                        )
                    ),
                    _FILED,
                    Assistant(("Filed: {filed.delta}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pending_release",
            (
                (
                    User(
                        (
                            "Read signoff for handoff {handoff}. A release was suggested but I don't have authorization.",
                            "Is {handoff} signed off? Check the record; don't release it on my behalf.",
                            "Before anyone sends {handoff} out, tell me its review status. I can't approve publication.",
                        )
                    ),
                    _STATUS,
                    Assistant(("{status.signoff}. Nothing was released.",)),
                ),
            ),
            _cases,
        ),
    ),
)
