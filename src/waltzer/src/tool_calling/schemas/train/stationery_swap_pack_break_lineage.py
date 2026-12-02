"""Trace opened parent packs into regrouped children without counting both."""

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
    rng = Random(8061)
    ids = iter(rng.sample(range(10000, 99999), 4800))
    for i in range(1200):
        parent, manifest, counter, tray = (str(next(ids)) for _ in range(4))
        item = rng.choice(("pencils", "erasers", "binder clips", "notecards"))
        a, b, loose = rng.randint(3, 16), rng.randint(2, 15), rng.randint(1, 8)
        stock = a + b + loose
        opened = stock + (rng.randint(1, 4) if i % 5 == 1 else 0)
        # Physical recount and measured free capacity are independent of lineage.
        counted = stock + (rng.choice((-1, 1)) if i % 5 == 2 else 0)
        if i % 5 == 3:
            free = None
        elif i % 5 == 4:
            free = stock - rng.randint(1, 5)
        else:
            free = stock + rng.randint(0, 12)
        yield (
            parent,
            (manifest, counter, tray, item, opened, a, b, loose, counted, free),
        )


_PARENTS = dict(_records())
_GROUPS = {row[0]: row[1:3] + row[5:8] for row in _PARENTS.values()}
_COUNTS = {row[1]: row[8] for row in _PARENTS.values()}
_CAPACITY = {row[2]: row[9] for row in _PARENTS.values()}


def _opened(parent):
    manifest, _, _, item, units, *_ = _PARENTS[parent]
    return {
        "item": item,
        "opened_units": units,
        "parent_retired": True,
        "manifest": manifest,
    }


def _groups(manifest):
    counter, tray, a, b, loose = _GROUPS[manifest]
    return {
        "child_a": a,
        "child_b": b,
        "loose": loose,
        "total": a + b + loose,
        "counter": counter,
        "tray": tray,
    }


def _count(counter):
    return {"counted_units": _COUNTS[counter]}


def _capacity(tray):
    free = _CAPACITY[tray]
    return {
        "free_units": free,
        "capacity": "unmeasured" if free is None else f"{free} item slots",
    }


def _stage(parent, tray):
    opened = _opened(parent)
    groups = _groups(opened["manifest"])
    total = groups["total"]
    if (
        tray != groups["tray"]
        or _CAPACITY.get(tray) is None
        or _CAPACITY[tray] < total
        or total != opened["opened_units"]
        or total != _COUNTS[groups["counter"]]
    ):
        return {"status": "held"}
    return {"status": "staged", "units": total}


def _branch(row):
    total = sum(row[5:8])
    if total != row[4]:
        return "lineage"
    if total != row[8]:
        return "count"
    return "capacity" if row[9] is None or row[9] < total else "stage"


def _cases(rng, count, *, branch=None):
    eligible = [
        (parent, row)
        for parent, row in _PARENTS.items()
        if branch is None or _branch(row) == branch
    ]
    for parent, row in rng.sample(eligible, count):
        yield {"parent": parent, "manifest": row[0], "counter": row[1], "tray": row[2]}


STAGE = User(
    (
        "For parent {parent}, stage both child groups and loose units in the assigned tray only if they account for the retired pack, agree with the physical recount and fit measured free capacity.",
        "Replay the breakdown of {parent}. Stage the regrouped contents only if the original total and the new floor count match the breakdown and the tray has measured room.",
        "You may stage the live units from opened pack {parent} after checking conservation, independent count and tray capacity. Hold if any check fails.",
    )
)
OPEN = Call("opened", parent="{parent}", save_as="opening")
GROUPS = Call("groups", manifest="{opening.manifest}", save_as="groups")
COUNT = Call("count", counter="{groups.counter}", save_as="floor")
CAPACITY = Call("capacity", tray="{groups.tray}", save_as="tray_space")

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("opened", _opened),
        ("groups", _groups),
        ("count", _count),
        ("capacity", _capacity),
        ("stage", _stage),
    )
}

SCHEMA = Schema(
    "stationery_swap_pack_break_lineage",
    (
        Tool(
            "opened",
            ("pack_opening", "parent_breakdown"),
            (
                "Read the retired parent's opening and manifest.",
                "Get original unit count and linked regrouping log.",
            ),
            (Parameter(("parent", "pack_id")),),
        ),
        Tool(
            "groups",
            ("child_manifest", "regroup_log"),
            (
                "Read child and loose quantities in item units.",
                "Get the regrouping counts and check references.",
            ),
            (Parameter(("manifest", "group_log")),),
        ),
        Tool(
            "count",
            ("floor_recount", "loose_stock_count"),
            (
                "Read the physical count of all live units.",
                "Get the independent post-break item tally.",
            ),
            (Parameter(("counter", "count_ref")),),
        ),
        Tool(
            "capacity",
            ("tray_capacity", "tray_space"),
            (
                "Read measured free slots, or unknown capacity.",
                "Read how many individual units the tray can still hold.",
            ),
            (Parameter(("tray", "tray_id")),),
        ),
        Tool(
            "stage",
            ("stage_regrouped", "stage_children"),
            (
                "Stage verified live contents in the assigned tray.",
                "Record staging only when lineage, count and space agree.",
            ),
            (Parameter(("parent", "pack_id")), Parameter(("tray", "tray_id"))),
        ),
    ),
    (
        Task(
            "stage",
            (
                (
                    STAGE,
                    OPEN,
                    GROUPS,
                    COUNT,
                    CAPACITY,
                    Call("stage", parent="{parent}", tray="{groups.tray}"),
                    Assistant(
                        (
                            "Staged {result.units} {opening.item}. The retired pack was not counted again.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="stage"),
        ),
        Task(
            "hold-lineage",
            (
                (
                    STAGE,
                    OPEN,
                    GROUPS,
                    Assistant(
                        (
                            "Held. Child groups and loose stock total {groups.total}, but the retired parent held {opening.opened_units} units.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="lineage"),
        ),
        Task(
            "hold-count",
            (
                (
                    STAGE,
                    OPEN,
                    GROUPS,
                    COUNT,
                    Assistant(
                        (
                            "Held. The regrouping log accounts for {groups.total}, but the floor recount found {floor.counted_units}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="count"),
        ),
        Task(
            "hold-capacity",
            (
                (
                    STAGE,
                    OPEN,
                    GROUPS,
                    COUNT,
                    CAPACITY,
                    Assistant(
                        (
                            "Held. The {groups.total} live units reconcile, but free capacity is {tray_space.capacity}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="capacity"),
        ),
        Task(
            "replay",
            (
                (
                    User(
                        (
                            "Replay pack {parent}: how many units went into each child and stayed loose? Don't stage anything.",
                            "For opened parent {parent}, explain the regrouping and compare it with the original units. Report only.",
                            "Trace live inventory from pack {parent} without counting the parent again or moving anything.",
                        )
                    ),
                    OPEN,
                    GROUPS,
                    Assistant(
                        (
                            "The retired pack opened with {opening.opened_units} {opening.item}. The log lists {groups.child_a} and {groups.child_b} in the child groups plus {groups.loose} loose, totaling {groups.total}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "manifest-only",
            (
                (
                    User(
                        (
                            "Read regrouping log {manifest} only; I need the child counts and loose units.",
                            "In manifest {manifest}, how are the item units divided after the pack break?",
                            "Give me the child breakdown straight from {manifest}, not a floor recount.",
                        )
                    ),
                    Call("groups", manifest="{manifest}"),
                    Assistant(
                        (
                            "Child A has {result.child_a}, child B {result.child_b}, and {result.loose} are loose: {result.total} item units.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "capacity-only",
            (
                (
                    User(
                        (
                            "What's the measured free capacity of tray {tray}? Don't stage anything.",
                            "Look up the open item slots in {tray}; report if they haven't been measured.",
                            "For tray {tray}, I just want the current capacity record in item units.",
                        )
                    ),
                    Call("capacity", tray="{tray}"),
                    Assistant(("Free capacity: {result.capacity}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
