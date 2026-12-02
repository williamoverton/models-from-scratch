"""Order the faces of a conjugate pair using two independent evidence sources."""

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


@dataclass(frozen=True)
class Pair:
    copy: str
    position: str
    leaves: tuple[str, str]
    anchor_rank: int | None
    anchor_face: str | None
    saved: str
    receipt: str


def _orders(leaves):
    a, b = leaves
    return (f"{a}/{b}", f"{b}/{a}")


def _compatible(leaves, rank, face):
    orders = _orders(leaves)
    if rank is None:
        return orders
    return tuple(order for order in orders if order.split("/")[rank - 1] == face)


def _registers():
    rng = Random(53779)
    pairs, served = {}, {}
    for gathering, pair_number in product(range(1, 26), range(1, 9)):
        position = f"G{gathering}/{pair_number}"
        marks = (True, False, None)
        # Cross the workroom's mark evidence with independently observed delivery orders.
        observations = list(product(marks, (0, 1), (0, 1)))
        rng.shuffle(observations)
        for supported, marked_order, delivered_order in observations:
            copy, receipt = (f"{rng.getrandbits(48):012x}" for _ in range(2))
            faces = rng.sample("ABCD", 4)
            leaves = ("/".join(faces[:2]), "/".join(faces[2:]))
            orders = _orders(leaves)
            marked_faces = orders[marked_order].split("/")
            rank = rng.randint(1, 4) if supported is not None else None
            face = None
            if rank is not None:
                if supported:
                    face = marked_faces[rank - 1]
                else:
                    opposite_parity = (
                        marked_faces[1::2] if rank % 2 else marked_faces[::2]
                    )
                    face = rng.choice(opposite_parity)
            pairs[copy, position] = Pair(
                copy, position, leaves, rank, face, rng.choice(orders), receipt
            )
            served[receipt] = orders[delivered_order]
    return pairs, served


_PAIRS, _SERVED = _registers()


def _fold(copy, pair):
    a, b = _PAIRS[copy, pair].leaves
    return {"leaf_a_recto_verso": a, "leaf_b_recto_verso": b}


def _collation(copy, pair):
    row = _PAIRS[copy, pair]
    return {"marked_page_rank": row.anchor_rank, "face": row.anchor_face}


def _index(copy, pair):
    return {"working_order": _PAIRS[copy, pair].saved}


def _save(copy, pair, order):
    row = _PAIRS[copy, pair]
    if _compatible(row.leaves, row.anchor_rank, row.anchor_face) != (order,):
        return {"status": "rejected"}
    return {"receipt": row.receipt, "saved_order": order}


def _served(receipt):
    return {"served_order": _SERVED[receipt]}


def _cases(rng, count, *, route=None):
    by_position = {}
    for row in _PAIRS.values():
        compatible = _compatible(row.leaves, row.anchor_rank, row.anchor_face)
        if len(compatible) == 2:
            branch = "two_orders"
        elif not compatible:
            branch = "conflict"
        elif compatible[0] == _SERVED[row.receipt]:
            branch = "verified"
        else:
            branch = "delivery_mismatch"
        if route is None or route == branch:
            by_position.setdefault(row.position, []).append((row, compatible))
    for position in rng.sample(list(by_position), count):
        row, compatible = rng.choice(by_position[position])
        yield {
            "copy": row.copy,
            "pair": position,
            "order": compatible[0] if len(compatible) == 1 else None,
        }


_COPY = Parameter(("copy", "copy_ref"))
_PAIR = Parameter(("pair", "fold_position"))
_FOLD = Call("fold", copy="{copy}", pair="{pair}", save_as="fold")
_COLLATION = Call("collation", copy="{copy}", pair="{pair}", save_as="mark")
_INDEX = Call("index", copy="{copy}", pair="{pair}", save_as="index")
_RECONSTRUCT = User(
    (
        "Reconstruct the page order for copy {copy}, pair {pair}, from the fold and collation. Save only a unique order, then check delivery if saved.",
        "For conjugate pair {pair} in {copy}, use the fold and the collation mark. Set the order only if both support exactly one; verify any save in delivery.",
        "Work out the reading sequence of {pair} in copy {copy}. Record it only if fold and collation leave one possibility, and compare the served sequence if saved.",
    )
)


def _reconstruct(route, reply):
    steps = (_RECONSTRUCT, _FOLD, _COLLATION)
    if route in ("verified", "delivery_mismatch"):
        steps += (
            Call(
                "save", copy="{copy}", pair="{pair}", order="{order}", save_as="write"
            ),
            Call("served", receipt="{write.receipt}", save_as="delivery"),
        )
    return Task(route, ((*steps, Assistant(reply)),), partial(_cases, route=route))


SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("fold", _fold),
        ("collation", _collation),
        ("index", _index),
        ("save", _save),
        ("served", _served),
    )
}

SCHEMA = Schema(
    "facsimile_conjugate_leaf_sequence_reconstruction",
    (
        Tool(
            "fold",
            ("read_fold_faces", "inspect_conjugate_fold"),
            (
                "Read each folded leaf's recto then verso.",
                "Read the recto/verso pairing, not leaf order.",
            ),
            (_COPY, _PAIR),
        ),
        Tool(
            "collation",
            ("read_collation_mark", "find_numbered_face"),
            (
                "Read the marked face's 1-based page rank in this pair.",
                "Find any collation face and its rank within the pair.",
            ),
            (_COPY, _PAIR),
        ),
        Tool(
            "index",
            ("read_working_order", "get_catalog_sequence"),
            (
                "Read the order currently in the working catalog.",
                "Look up the saved workroom sequence.",
            ),
            (_COPY, _PAIR),
        ),
        Tool(
            "save",
            ("save_reading_order", "record_face_sequence"),
            (
                "Save the supported face order separated with slashes.",
                "Write a unique four-face order as A/B/C/D.",
            ),
            (_COPY, _PAIR, Parameter(("order", "face_sequence"))),
        ),
        Tool(
            "served",
            ("read_served_order", "check_delivery_sequence"),
            (
                "Look up the delivered manifest by save receipt.",
                "Read the separate delivery sequence for this receipt.",
            ),
            (Parameter(("receipt", "save_receipt")),),
        ),
    ),
    (
        Task(
            "face_pairing",
            (
                (
                    User(
                        (
                            "Read the fold grouping for {pair} in {copy}.",
                            "What are the recto and verso labels on the two leaves at {pair} of {copy}?",
                            "Show the fold-side evidence for copy {copy}, pair {pair}.",
                        )
                    ),
                    _FOLD,
                    Assistant(
                        (
                            "Leaf A recto/verso: {fold.leaf_a_recto_verso}; leaf B: {fold.leaf_b_recto_verso}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rank_mark",
            (
                (
                    User(
                        (
                            "Read the numbered face evidence for {pair} in {copy}.",
                            "What face and rank does the collation mark give for copy {copy}, pair {pair}?",
                            "Get the recorded collation mark within {pair} of {copy}.",
                        )
                    ),
                    _COLLATION,
                    Assistant(
                        (
                            "Collation face: {mark.face}; rank: {mark.marked_page_rank} (None means no legible mark).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "working_index",
            (
                (
                    User(
                        (
                            "Read the current working order for {pair} of {copy} without reconstructing it.",
                            "What's already in the working index for copy {copy}, pair {pair}?",
                            "Show the workroom's stored sequence for {pair} in {copy}, not a new one.",
                        )
                    ),
                    _INDEX,
                    Assistant(("The workroom has {index.working_order}.",)),
                ),
            ),
            _cases,
        ),
        _reconstruct(
            "two_orders",
            (
                "Both {fold.leaf_a_recto_verso}/{fold.leaf_b_recto_verso} and {fold.leaf_b_recto_verso}/{fold.leaf_a_recto_verso} fit. I left the order unchanged.",
            ),
        ),
        _reconstruct(
            "conflict",
            (
                "Neither fold order puts {mark.face} at rank {mark.marked_page_rank}. I didn't save a sequence.",
            ),
        ),
        _reconstruct(
            "verified",
            ("I saved {write.saved_order} and confirmed the same order in delivery.",),
        ),
        _reconstruct(
            "delivery_mismatch",
            (
                "I saved {write.saved_order}, but delivery shows {delivery.served_order}. The delivered order isn't verified.",
            ),
        ),
    ),
    offer_all_tools=True,
)
