"""Gate facsimile gap markers on physical evidence, not on an empty image slot."""

from dataclasses import dataclass
from functools import partial
from itertools import product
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

_LOSS = ("matched torn stub; leaf gone", "matched detached stub; leaf gone")
_SURVIVING = ("turned and matched intact leaf", "foldout opened; leaf present")
_INCONCLUSIVE = ("stub not matched to this leaf", "gutter obscured; leaf not located")


@dataclass(frozen=True)
class Leaf:
    copy: str
    position: str
    conjugate: str | None
    physical: str
    image: str | None
    slot: str
    receipt: str


def _registers():
    rng = Random(48963)
    leaves, delivery = {}, {}
    for gathering, number in product(range(1, 26), range(1, 9)):
        position = f"G{gathering}/{number}"
        conjugate = f"G{gathering}/{9 - number}"
        gone = rng.choice(_LOSS)
        intact = rng.choice(_SURVIVING)
        # Capture and bench records need not agree on whether the leaf still exists.
        observations = [
            (True, gone, False, "leaf absent"),
            (True, gone, False, "scan pending"),
            (True, intact, False, "scan pending"),
            (True, rng.choice((intact, gone)), True, "image available"),
            (True, rng.choice(_INCONCLUSIVE), False, "scan pending"),
            (False, gone, False, "not listed"),
        ]
        rng.shuffle(observations)
        for expected, physical, scanned, mirror_marker in observations:
            copy, slot, receipt, file = (
                f"{rng.getrandbits(48):012x}" for _ in range(4)
            )
            leaf = Leaf(
                copy,
                position,
                conjugate if expected else None,
                physical,
                file if scanned else None,
                slot,
                receipt,
            )
            leaves[copy, position] = leaf
            # The delivery desk's separate snapshot can still show the prior placeholder.
            delivery[slot] = mirror_marker
    return leaves, delivery


_LEAVES, _DELIVERY = _registers()
_SLOTS = {leaf.slot: leaf for leaf in _LEAVES.values()}
_RECEIPTS = {leaf.receipt: leaf.slot for leaf in _LEAVES.values()}


def _collation(copy, leaf):
    mate = _LEAVES[copy, leaf].conjugate
    return {"expected": mate is not None, "conjugate": mate}


def _physical(copy, leaf):
    return {"bench_note": _LEAVES[copy, leaf].physical}


def _scan(copy, leaf):
    row = _LEAVES[copy, leaf]
    return {"slot": row.slot, "image": row.image}


def _mark(slot):
    row = _SLOTS[slot]
    if row.conjugate is None or row.image is not None or row.physical not in _LOSS:
        return {"status": "rejected"}
    return {"marker": "leaf absent", "receipt": row.receipt}


def _delivery(receipt):
    return {"visible_marker": _DELIVERY[_RECEIPTS[receipt]]}


def _route(row):
    if row.conjugate is None:
        return "outside_collation"
    if row.image is not None:
        return "captured"
    if row.physical in _SURVIVING:
        return "rescan"
    if row.physical in _INCONCLUSIVE:
        return "uncertain"
    return "confirmed" if _DELIVERY[row.slot] == "leaf absent" else "disagrees"


def _cases(rng, count, *, route=None):
    # One distinct collation coordinate per case, including in read-only tasks.
    by_position = {}
    for row in _LEAVES.values():
        if route is None or _route(row) == route:
            by_position.setdefault(row.position, []).append(row)
    for position in rng.sample(list(by_position), count):
        yield {"copy": rng.choice(by_position[position]).copy, "leaf": position}


_COPY = Parameter(("copy", "copy_ref"))
_LEAF = Parameter(("leaf", "leaf_position"))
_COLLATION = Call("collation", copy="{copy}", leaf="{leaf}", save_as="collation")
_PHYSICAL = Call("physical", copy="{copy}", leaf="{leaf}", save_as="bench")
_SCAN = Call("scan", copy="{copy}", leaf="{leaf}", save_as="scan")
_GATE = User(
    (
        "For copy {copy}, publish a gap marker at {leaf} only if the expected leaf is physically gone and has no image. If you publish it, check the delivery view.",
        "Review {leaf} of {copy} for a leaf-absent label. Apply it only to an expected leaf with proven physical loss and no scan; confirm what delivery shows if applied.",
        "Copy {copy}, leaf {leaf}: mark it absent only if collation expects it, physical loss is proven and there's no image. Check delivery after any change.",
    )
)


def _gate(route, reply):
    steps = (_GATE, _COLLATION)
    if route != "outside_collation":
        steps += (_PHYSICAL, _SCAN)
    if route in ("confirmed", "disagrees"):
        steps += (
            Call("mark", slot="{scan.slot}", save_as="write"),
            Call("delivery", receipt="{write.receipt}", save_as="delivery"),
        )
    return Task(route, ((*steps, Assistant(reply)),), partial(_cases, route=route))


SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("collation", _collation),
        ("physical", _physical),
        ("scan", _scan),
        ("mark", _mark),
        ("delivery", _delivery),
    )
}

SCHEMA = Schema(
    "facsimile_missing_leaf_publication_gate",
    (
        Tool(
            "collation",
            ("read_collation", "expected_leaf"),
            (
                "Read expected position and conjugate.",
                "Look up the copy's collation slot.",
            ),
            (_COPY, _LEAF),
        ),
        Tool(
            "physical",
            ("read_bench_note", "inspect_leaf_record"),
            (
                "Read the physical inspection note.",
                "Retrieve bench evidence for a leaf.",
            ),
            (_COPY, _LEAF),
        ),
        Tool(
            "scan",
            ("read_image_slot", "find_leaf_scan"),
            (
                "Look up the scan slot and image.",
                "Read the image inventory for a leaf.",
            ),
            (_COPY, _LEAF),
        ),
        Tool(
            "mark",
            ("publish_leaf_absence", "set_gap_marker"),
            (
                "Publish a proven leaf-absent marker.",
                "Mark a verified physical gap in the facsimile.",
            ),
            (Parameter(("slot", "image_slot")),),
        ),
        Tool(
            "delivery",
            ("read_delivery_marker", "check_served_label"),
            (
                "Read the separate delivery view by receipt.",
                "Read the marker served for a publication receipt.",
            ),
            (Parameter(("receipt", "publication_receipt")),),
        ),
    ),
    (
        Task(
            "expected",
            (
                (
                    User(
                        (
                            "What does collation say about {leaf} in {copy}?",
                            "Check whether {leaf} is expected in copy {copy} and look up its mate.",
                            "Read the collation slot in copy {copy} at {leaf}.",
                        )
                    ),
                    _COLLATION,
                    Assistant(
                        (
                            "Expected: {collation.expected}; conjugate: {collation.conjugate}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bench",
            (
                (
                    User(
                        (
                            "What did the bench examiner note for {leaf} in {copy}?",
                            "Read the physical inspection of {leaf} in copy {copy}.",
                            "I need the raw bench finding for copy {copy} at {leaf}.",
                        )
                    ),
                    _PHYSICAL,
                    Assistant(("Bench note: {bench.bench_note}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scan_inventory",
            (
                (
                    User(
                        (
                            "Show the image inventory entry for {leaf} in {copy}.",
                            "Read the scan slot and its image for copy {copy} at {leaf}.",
                            "What's in the image register for {leaf} of copy {copy}?",
                        )
                    ),
                    _SCAN,
                    Assistant(
                        (
                            "Slot {scan.slot}; image value: {scan.image} (None means no file).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _gate(
            "captured",
            (
                "There is already an image at this position, so I didn't publish a gap marker.",
            ),
        ),
        _gate(
            "rescan",
            (
                "The bench found the intact leaf, but the slot is empty. It needs a scan, not an absence label.",
            ),
        ),
        _gate(
            "uncertain",
            (
                "The slot is empty, but the bench evidence doesn't establish loss: {bench.bench_note}. I left the marker unchanged.",
            ),
        ),
        _gate(
            "outside_collation",
            (
                "The leaf isn't expected in this copy's collation. I didn't add a gap marker.",
            ),
        ),
        _gate(
            "confirmed",
            (
                "I published the leaf-absent marker and confirmed it in the delivery view.",
            ),
        ),
        _gate(
            "disagrees",
            (
                "The write recorded leaf absent, but delivery still shows {delivery.visible_marker}. Publication isn't verified.",
            ),
        ),
    ),
    offer_all_tools=True,
)
