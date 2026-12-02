"""Record only visible, corroborated order constraints on exhibit layout metadata."""

from functools import partial
from itertools import permutations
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
    rng = Random(13715)
    states = [
        state
        for state in ("total", "partial", "conflict", "unseen")
        for _ in range(180)
    ]
    ids = iter(rng.sample(range(1000, 9999), 3 * len(states)))
    rng.shuffle(states)
    for state in states:
        proof, primary, witness = (str(next(ids)) for _ in range(3))
        a, b, c = rng.sample(
            ("arch", "tab", "moon", "kite", "fan", "leaf", "rim", "wing"), 3
        )
        pieces = tuple(sorted((a, b, c)))
        two_edges = ((a, b), (b, c))
        edges = (
            two_edges
            if state in ("total", "conflict")
            else ((a, b),)
            if state == "partial"
            else ()
        )
        if state == "conflict":
            witness_edges = ((b, a), (b, c))
        else:
            witness_edges = edges
        locations = rng.sample(
            ("upper seam", "left notch", "rim bend", "lower joint", "tip"), 2
        )
        coverage = rng.choice(("glare", "outside crop", "no visible crossing"))
        # Existing layout constraints are separate metadata, not physical evidence.
        old = rng.choice(((), ((c, a),), ((a, b),)))
        yield (
            proof,
            (
                state,
                pieces,
                primary,
                witness,
                edges,
                witness_edges,
                locations,
                coverage,
                old,
            ),
        )


_PROOFS = dict(_records())
_WITNESSES = {row[3]: row for row in _PROOFS.values()}


def _display(edges):
    return "; ".join(f"{top} over {bottom}" for top, bottom in edges) or "none"


def _orders(pieces, edges):
    return [
        order
        for order in permutations(pieces)
        if all(order.index(top) < order.index(bottom) for top, bottom in edges)
    ]


def _overlaps(proof):
    _, pieces, primary, witness, edges, _, locations, coverage, _ = _PROOFS[proof]
    return {
        "capture": primary,
        "check": witness,
        "pieces": ", ".join(pieces),
        "visible_above": _display(edges),
        "sites": ", ".join(locations[: len(edges)]) or "none",
        "other_crossings": coverage if len(edges) < 2 else "not needed",
    }


def _witness(capture):
    _, _, _, _, _, edges, locations, coverage, _ = _WITNESSES[capture]
    return {
        "method": "raking-light inspection",
        "visible_above": _display(edges),
        "sites": ", ".join(locations[: len(edges)]) or "none",
        "other_crossings": coverage if len(edges) < 2 else "not needed",
    }


def _pieces(proof):
    return {"pieces": ", ".join(_PROOFS[proof][1])}


def _layout(proof):
    return {"saved_constraints": _display(_PROOFS[proof][8])}


def _save(proof, capture, check, constraints):
    _, pieces, primary, witness, edges, verified, *_ = _PROOFS[proof]
    if (
        (capture, check, constraints) != (primary, witness, _display(edges))
        or not edges
        or set(edges) != set(verified)
        or not _orders(pieces, (*edges, *verified))
    ):
        return {"status": "rejected"}
    return {"status": "saved to layout only"}


def _cases(rng, count, *, state=None):
    keys = [proof for proof, row in _PROOFS.items() if state is None or row[0] == state]
    return ({"proof": proof} for proof in rng.sample(keys, count))


PROOF = Parameter(("proof", "exhibit_sheet"))
CHECK = Parameter(("capture", "inspection_ref"))
OVERLAPS = Call("overlaps", proof="{proof}", save_as="photo")
WITNESS = Call("witness", capture="{photo.check}", save_as="observed")
REBUILD = User(
    (
        "Rebuild the layout constraints for {proof} from the overlap photo and independent inspection. Save corroborated edges only; leave the layout alone if they conflict or there are none.",
        "Update {proof}'s layout metadata using crossings the photo and second inspection agree on. Do not write anything if they disagree or show no order.",
        "For proof {proof}, compare both overlap records before saving any layout order. Keep unknown edges open; if the evidence conflicts or establishes nothing, don't save.",
    )
)
SAVE = Call(
    "save",
    proof="{proof}",
    capture="{photo.capture}",
    check="{photo.check}",
    constraints="{photo.visible_above}",
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("overlaps", _overlaps),
        ("witness", _witness),
        ("pieces", _pieces),
        ("layout", _layout),
        ("save", _save),
    )
}
SCHEMA = Schema(
    "stained_paper_proof_transparency_stack_order",
    (
        Tool(
            "overlaps",
            ("read_overlap_photo", "photo_crossings"),
            (
                "Read visible order at crossings and the independent inspection reference.",
                "Retrieve photographed layer crossings.",
            ),
            (PROOF,),
        ),
        Tool(
            "witness",
            ("read_raking_inspection", "check_visible_layers"),
            (
                "Read independent raking-light observations of the same crossings.",
                "Find independently observed layer order by inspection reference.",
            ),
            (CHECK,),
        ),
        Tool(
            "pieces",
            ("list_transparency_pieces", "read_piece_inventory"),
            (
                "List components without implying layer order.",
                "Retrieve the proof's unordered paper inventory.",
            ),
            (PROOF,),
        ),
        Tool(
            "layout",
            ("read_layout_order", "saved_stack_edges"),
            (
                "Read currently stored layout-order constraints.",
                "Show the catalogued stack edges, not fresh observations.",
            ),
            (PROOF,),
        ),
        Tool(
            "save",
            ("save_stack_constraints", "replace_layout_edges"),
            (
                "Replace layout constraints with corroborated above-edges only.",
                "Set evidence-backed order metadata; no physical handling.",
            ),
            (
                PROOF,
                CHECK,
                Parameter(("check", "witness_ref")),
                Parameter(("constraints", "above_edges")),
            ),
        ),
    ),
    tuple(
        Task(
            f"rebuild_{state}",
            ((REBUILD, OVERLAPS, WITNESS, *calls, Assistant((answer,))),),
            partial(_cases, state=state),
        )
        for state, calls, answer in (
            (
                "total",
                (SAVE,),
                "Saved {photo.visible_above}. Those constraints fix the relative order of all three pieces.",
            ),
            (
                "partial",
                (SAVE,),
                "Saved only {photo.visible_above}. The third piece's position remains undetermined.",
            ),
            (
                "conflict",
                (),
                "The photo records {photo.visible_above}, but the independent inspection records {observed.visible_above}. No consistent order fits both. I left the layout unchanged.",
            ),
            (
                "unseen",
                (),
                "Neither source shows a crossing that establishes order. I left the layout unchanged.",
            ),
        )
    )
    + (
        Task(
            "inventory",
            (
                (
                    User(
                        (
                            "Which paper pieces belong to {proof}, regardless of stacking?",
                            "List the components of proof {proof}; I don't need layer order.",
                            "What pieces make up {proof}? Give me the inventory only.",
                        )
                    ),
                    Call("pieces", proof="{proof}"),
                    Assistant(("Pieces: {result.pieces}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "current_metadata",
            (
                (
                    User(
                        (
                            "Which stack constraints are already saved on {proof}?",
                            "Show me {proof}'s current layout-order metadata without reviewing photos.",
                            "Read back the order edges on file for {proof}; don't change them.",
                        )
                    ),
                    Call("layout", proof="{proof}"),
                    Assistant(("Saved constraints: {result.saved_constraints}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "photo_only",
            (
                (
                    User(
                        (
                            "Which crossings on {proof} are visibly ordered in the photo alone?",
                            "Read photographed overlaps for {proof}; don't check the second inspection.",
                            "What layer order does the overlap photo of {proof} actually show?",
                        )
                    ),
                    OVERLAPS,
                    Assistant(
                        (
                            "Photographed edges: {photo.visible_above}. Sites: {photo.sites}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
