"""Keep artwork parts, one presentation group and protective backing distinct."""

from functools import partial
from itertools import combinations, product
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


_FAMILIES = (
    ("left print", "right print", "center print", "title print"),
    ("front panel", "return panel", "side panel", "top panel"),
    ("lid", "base", "finial", "insert"),
    ("negative", "contact print", "proof", "test strip"),
    ("upper cast", "lower cast", "middle cast", "end cast"),
    ("veil", "drawing", "silhouette", "tracing"),
    ("map", "legend", "inset", "scale strip"),
    ("plate", "impression", "counterproof", "trial print"),
)
_PART_SETS = tuple(
    parts
    for family in _FAMILIES
    for size in (2, 3, 4)
    for parts in combinations(family, size)
)
_MOUNTS = ("tray", "rail", "frame", "shelf", "box", "cradle", "screen", "plinth")
_BACKINGS = ("foam liner", "card spacer", "felt pad", "corrugated sheet")


def _records():
    rng = Random(43759)
    specs = list(
        product(
            _PART_SETS,
            _MOUNTS,
            _BACKINGS,
            (
                "verified",
                "wrong_art_count",
                "wrong_group_count",
                "wrong_receipt",
                "part_missing",
                "packing_in_plan",
            ),
        )
    )
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x1000, 0x20000), 5 * len(specs)))
    for parts, mount, backing, outcome in specs:
        work, inventory, plan, receipt, prior_receipt = (
            f"{next(codes):05x}" for _ in range(5)
        )
        art = tuple(rng.sample(parts, len(parts)))
        fitted = tuple(rng.sample(parts, len(parts)))
        if outcome == "part_missing":
            fitted = fitted[:-1]
        if outcome == "packing_in_plan":
            fitted = tuple(rng.sample((*parts, backing), len(parts) + 1))
        observed_count = (
            len(parts) + rng.choice((-1, 1))
            if outcome == "wrong_art_count"
            else len(parts)
        )
        yield (
            work,
            {
                "art": art,
                "mount": mount,
                "backing": backing,
                "fitted": fitted,
                "inventory": inventory,
                "plan": plan,
                "receipt": receipt,
                "outcome": outcome,
                "index": {
                    "art_count": observed_count,
                    "groups": 2 if outcome == "wrong_group_count" else 1,
                    "receipt": prior_receipt if outcome == "wrong_receipt" else receipt,
                },
            },
        )


_RECORDS = dict(_records())


def _inventory(work):
    row = _RECORDS[work]
    return {
        "art": ", ".join(row["art"]),
        "packing_only": row["backing"],
        "inventory": row["inventory"],
    }


def _plan(work):
    row = _RECORDS[work]
    return {
        "mount": row["mount"],
        "fitted": ", ".join(row["fitted"]),
        "groups": 1,
        "plan": row["plan"],
    }


def _packing(work):
    row = _RECORDS[work]
    return {
        "backing": row["backing"],
        "protects": ", ".join(row["art"]),
        "packed_with": row["mount"],
        "display": "exclude",
    }


def _write(work, inventory, plan):
    row = _RECORDS[work]
    if (inventory, plan) != (row["inventory"], row["plan"]) or set(row["art"]) != set(
        row["fitted"]
    ):
        return {"status": "inventory and plan do not match"}
    return {"art_count": len(row["art"]), "groups": 1, "receipt": row["receipt"]}


def _observe(work):
    return dict(_RECORDS[work]["index"])


def _cases(rng, count, *, outcome=None, intent="manifest"):
    pool = {}
    for work, row in _RECORDS.items():
        if outcome is not None and row["outcome"] != outcome:
            continue
        art = frozenset(row["art"])
        fitted = frozenset(row["fitted"])
        if intent == "components":
            key = (art, row["backing"])
        elif intent == "group":
            key = (row["mount"], fitted)
        elif intent == "packing":
            key = (art, row["backing"], row["mount"])
        else:
            key = (art, row["backing"], row["mount"], fitted)
        pool.setdefault(key, work)
    for work in rng.sample(list(pool.values()), count):
        yield {"work": work}


WORK = Parameter(("work", "artwork_ref"))
INVENTORY = Parameter(("inventory", "parts_record"))
PLAN = Parameter(("plan", "mount_plan_ref"))
READ_ART = Call("inventory", work="{work}", save_as="parts")
READ_PLAN = Call("plan", work="{work}", save_as="mounting")
WRITE = Call(
    "write",
    work="{work}",
    inventory="{parts.inventory}",
    plan="{mounting.plan}",
    save_as="write",
)
OBSERVE = Call("observe", work="{work}", save_as="seen")
REQUEST = User(
    (
        "File {work}'s one-group mount manifest only if the mount plan covers exactly its artwork parts, not the packing backing. Check the filed counts.",
        "For {work}, compare the art inventory to the single presentation group. File and verify the manifest only on an exact match with no packing included.",
        "Record the grouped mount for {work} and confirm its counts, but only if the planned members match the art inventory exactly. Backing used for transit isn't art.",
    )
)


def _manifest_task(outcome, reply):
    extra = (
        (WRITE, OBSERVE)
        if outcome
        in ("verified", "wrong_art_count", "wrong_group_count", "wrong_receipt")
        else ()
    )
    return Task(
        outcome,
        ((REQUEST, READ_ART, READ_PLAN, *extra, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SIMULATIONS = {
    "inventory": (direct_case, _inventory),
    "plan": (direct_case, _plan),
    "packing": (direct_case, _packing),
    "write": (direct_case, _write),
    "observe": (direct_case, _observe),
}

SCHEMA = Schema(
    id="art_portfolio_multi_piece_mounting_manifest",
    offer_all_tools=True,
    tools=(
        Tool(
            "inventory",
            ("read_art_parts", "artwork_component_record"),
            (
                "Read the artwork parts and the separately classified backing.",
                "List physical art components separately from packing.",
            ),
            (WORK,),
        ),
        Tool(
            "plan",
            ("read_mount_plan", "presentation_group_plan"),
            (
                "Read the planned presentation mount and its members.",
                "Find what the one presentation group would contain.",
            ),
            (WORK,),
        ),
        Tool(
            "packing",
            ("read_transit_backing", "packing_support_record"),
            (
                "Read backing used to protect the work in transit.",
                "Find the protective sheet and what it is packed with.",
            ),
            (WORK,),
        ),
        Tool(
            "write",
            ("file_mount_manifest", "save_presentation_manifest"),
            (
                "File one group's manifest using matching inventory and plan references.",
                "Write a mount manifest from the two matching records.",
            ),
            (WORK, INVENTORY, PLAN),
        ),
        Tool(
            "observe",
            ("read_manifest_register", "observe_mount_counts"),
            (
                "Read recorded counts and receipt from the register.",
                "Independently observe the manifest's art and group counts.",
            ),
            (WORK,),
        ),
    ),
    tasks=(
        _manifest_task(
            "verified",
            "The register confirms {seen.art_count} art parts in {seen.groups} mount group ({seen.receipt}). {parts.packing_only} stays out.",
        ),
        _manifest_task(
            "wrong_art_count",
            "The register has receipt {seen.receipt} but lists {seen.art_count} art parts; filing returned {write.art_count}. I can't verify the manifest.",
        ),
        _manifest_task(
            "wrong_group_count",
            "The register has receipt {seen.receipt} but lists {seen.groups} mount groups; filing returned {write.groups}. I can't verify the manifest.",
        ),
        _manifest_task(
            "wrong_receipt",
            "The counts match, but the register shows receipt {seen.receipt} instead of {write.receipt}. I can't verify the manifest.",
        ),
        _manifest_task(
            "part_missing",
            "Nothing filed: the mount lists {mounting.fitted}; the artwork consists of {parts.art}.",
        ),
        _manifest_task(
            "packing_in_plan",
            "Nothing filed: the mount includes {parts.packing_only}, which the inventory classifies as packing only.",
        ),
        Task(
            "read_components",
            (
                (
                    User(
                        (
                            "Which physical parts count as artwork in {work}? Identify any backing separately.",
                            "Inventory the art in {work}; I don't want the mount or packing counted as a piece.",
                            "Read {work}'s art component list and distinguish the packing item.",
                        )
                    ),
                    READ_ART,
                    Assistant(
                        ("Artwork: {parts.art}. Packing only: {parts.packing_only}.",)
                    ),
                ),
            ),
            partial(_cases, intent="components"),
        ),
        Task(
            "read_group",
            (
                (
                    User(
                        (
                            "What fits together in the planned presentation mount for {work}? No filing.",
                            "Read the proposed display group for {work}, not the physical inventory.",
                            "What mount and members does {work}'s presentation plan specify?",
                        )
                    ),
                    READ_PLAN,
                    Assistant(
                        (
                            "The plan puts {mounting.fitted} in one {mounting.mount} group.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="group"),
        ),
        Task(
            "read_packing",
            (
                (
                    User(
                        (
                            "What transit backing protects {work}, and what is it packed with?",
                            "Read the packing docket for {work}: backing, parts protected and accompanying mount.",
                            "Check {work}'s transport backing, including which pieces it protects and the mount it ships with.",
                        )
                    ),
                    Call("packing", work="{work}"),
                    Assistant(
                        (
                            "{result.backing} protects {result.protects} and ships with the {result.packed_with}; exclude it from display.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="packing"),
        ),
    ),
)
