"""Distinguish a decorative paper print's sheet position from its artwork variant."""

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


def _archive():
    rng = Random(5041)
    positions = tuple(
        f"row {row} col {col}" for row, col in product(range(1, 5), repeat=2)
    )
    variants = (
        "reed border",
        "dotted frame",
        "amber fan",
        "blue sprig",
        "double ring",
        "red arch",
        "green vine",
        "black rosette",
        "silver star",
        "ochre leaf",
        "fern frame",
        "plum diamond",
    )
    matches = list(product((True, False), (True, False), positions, variants))
    rng.shuffle(matches)
    ids = iter(rng.sample(range(1000, 9999), len(matches) * 5))
    pairs, inspections, layouts, proofs, accessions = [], {}, {}, {}, {}
    for same_position, same_variant, pos_a, art_a in matches:
        copy, peer, sheet_a, sheet_b, proof = (f"M{next(ids)}" for _ in range(5))
        pos_b = (
            pos_a
            if same_position
            else rng.choice([pos for pos in positions if pos != pos_a])
        )
        art_b = (
            art_a
            if same_variant
            else rng.choice([art for art in variants if art != art_a])
        )
        inspections[copy] = {"sheet": sheet_a, "position": pos_a, "variant": art_a}
        inspections[peer] = {"sheet": sheet_b, "position": pos_b, "variant": art_b}
        layouts[sheet_a, pos_a] = copy
        layouts[sheet_b, pos_b] = peer
        proofs[proof] = rng.choice(variants)
        accessions[copy] = rng.choice(("folio rack", "teaching tray", "print drawer"))
        pairs.append(
            dict(copy=copy, peer=peer, sheet=sheet_a, position=pos_a, proof=proof)
        )
    return pairs, inspections, layouts, proofs, accessions


_PAIRS, _INSPECTIONS, _LAYOUTS, _PROOFS, _ACCESSIONS = _archive()


def _cases(rng, count, *, match=None):
    eligible = []
    for row in _PAIRS:
        a, b = _INSPECTIONS[row["copy"]], _INSPECTIONS[row["peer"]]
        observed = (a["position"] == b["position"], a["variant"] == b["variant"])
        if match is None or match == observed:
            eligible.append(row)
    return rng.sample(eligible, count)


def _inspect(copy):
    return _INSPECTIONS[copy]


def _slot(sheet, position):
    return {"copy": _LAYOUTS[sheet, position]}


def _proof(proof):
    return {"variant": _PROOFS[proof]}


def _location(copy):
    return {"location": _ACCESSIONS[copy]}


COMPARE = User(
    (
        "Compare paper prints {copy} and {peer} from their own inspection records. Do the sheet positions match, and separately do the decorative variants match? No edits.",
        "For copies {copy} and {peer}, verify the artwork variant and sheet slot separately. Read each copy's observation; one match doesn't settle the other.",
        "Check whether {copy} and {peer} have matching positions and matching designs. Compare their recorded inspections without editing the catalog.",
    )
)


def _comparison(match, reply):
    return Task(
        reply[0],
        (
            (
                COMPARE,
                Call("inspect", copy="{copy}", save_as="first"),
                Call("inspect", copy="{peer}", save_as="second"),
                Assistant((reply[1],)),
            ),
        ),
        partial(_cases, match=match),
    )


COPY = Parameter(("copy", "paper_print"))
SIMULATIONS = {
    "inspect": (direct_case, _inspect),
    "slot": (direct_case, _slot),
    "proof": (direct_case, _proof),
    "location": (direct_case, _location),
}
SCHEMA = Schema(
    id="museum_badge_archive_sheet_position_vs_variant",
    offer_all_tools=True,
    tools=(
        Tool(
            "inspect",
            ("read_print_inspection", "observed_print_marks"),
            (
                "Read one copy's observed sheet slot and design.",
                "Get the independently recorded position and variant for a copy.",
            ),
            (COPY,),
        ),
        Tool(
            "slot",
            ("lookup_sheet_slot", "copy_at_position"),
            (
                "Find the layout entry at one exact sheet slot.",
                "Look up a decorative print by parent sheet and position.",
            ),
            (Parameter(("sheet", "layout_sheet")), Parameter(("position", "slot"))),
        ),
        Tool(
            "proof",
            ("read_artwork_proof", "proof_variant"),
            (
                "Read the design name on an artwork proof.",
                "Look up the decorative variant caption for a proof.",
            ),
            (Parameter(("proof", "art_proof")),),
        ),
        Tool(
            "location",
            ("read_print_storage", "copy_shelf_register"),
            (
                "Find a loose print's storage location.",
                "Read the copy's physical filing place, not its sheet position.",
            ),
            (COPY,),
        ),
        Tool(
            "annotate",
            ("add_variant_annotation", "file_design_correction"),
            (
                "File an authorized variant correction for a copy.",
                "Write a copy-level artwork label from a documented check.",
            ),
            (COPY, Parameter(("variant", "design_label"))),
        ),
    ),
    tasks=(
        _comparison(
            (True, True),
            (
                "both_match",
                "Both match: {first.position} and {first.variant}. The copies are on separate sheets, {first.sheet} and {second.sheet}.",
            ),
        ),
        _comparison(
            (True, False),
            (
                "slot_only",
                "Both are {first.position}, but the variants differ: {first.variant} versus {second.variant}.",
            ),
        ),
        _comparison(
            (False, True),
            (
                "variant_only",
                "Both are {first.variant}, but the positions differ: {first.position} versus {second.position}.",
            ),
        ),
        _comparison(
            (False, False),
            (
                "neither_matches",
                "Neither matches: {first.position} versus {second.position}, and {first.variant} versus {second.variant}.",
            ),
        ),
        Task(
            "layout_slot",
            (
                (
                    User(
                        (
                            "Which catalog copy is at the {position} slot on sheet {sheet}?",
                            "Look up {sheet}, position {position}; I need the copy number, not an artwork name.",
                            "Read the layout register at {position} on {sheet}. What paper print does it list?",
                        )
                    ),
                    Call("slot", sheet="{sheet}", position="{position}"),
                    Assistant(("The layout lists {result.copy}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_caption",
            (
                (
                    User(
                        (
                            "What design name is printed on artwork proof {proof}?",
                            "Read the variant caption on proof {proof}, not a sheet position.",
                            "Which decorative variant does the artwork proof {proof} name?",
                        )
                    ),
                    Call("proof", proof="{proof}"),
                    Assistant(("The proof names the {result.variant} variant.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "storage_only",
            (
                (
                    User(
                        (
                            "Find where copy {copy} is stored. I heard its variant might be wrong but haven't checked.",
                            "Where do I pull loose print {copy}? I don't have evidence for a new design label.",
                            "Give me the filing location for {copy}. Leave the variant alone until we have a proof.",
                        )
                    ),
                    Call("location", copy="{copy}"),
                    Assistant(
                        (
                            "{copy} is in the {result.location}. I left the variant unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
