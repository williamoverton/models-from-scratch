"""Assess narrowly scoped claims about fictional miniature box art."""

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


MOTIFS = (
    "paper kite",
    "blue teacup",
    "copper snail",
    "spotted pear",
    "brass moon",
    "pink shell",
)
EDITIONS = ("Orchard", "Lantern", "Brook", "Thimble")
REGIONS = ("title badge", "corner medallion", "lower ribbon", "side cartouche")


def _catalog():
    rng = Random(74201)
    records = {}
    boxes = rng.sample(range(10000, 99999), 5000)
    crops = rng.sample(range(10000, 99999), len(boxes))
    for number, crop in zip(boxes, crops):
        claim_edition = rng.choice(EDITIONS)
        crop_edition = rng.choice(
            (
                claim_edition,
                claim_edition,
                claim_edition,
                rng.choice(
                    [edition for edition in EDITIONS if edition != claim_edition]
                ),
            )
        )
        left, top = rng.randrange(10, 50), rng.randrange(10, 50)
        right, bottom = left + rng.randrange(6, 15), top + rng.randrange(6, 15)
        crop_rect = rng.choice(
            (
                (
                    left - rng.randrange(1, 5),
                    top - 2,
                    right + 2,
                    bottom + rng.randrange(1, 5),
                ),
                (left + rng.randrange(1, 5), top - 2, right + 2, bottom + 2),
                (left - 2, top + rng.randrange(1, 5), right + 2, bottom + 2),
                (left - 8, top - 2, left, bottom + 2),
                (left - 2, bottom + rng.randrange(0, 4), right + 2, bottom + 8),
            )
        )
        expected = rng.choice(MOTIFS)
        observed = rng.choice(
            (expected, rng.choice([motif for motif in MOTIFS if motif != expected]))
        )
        records[f"B{number}"] = {
            "region": rng.choice(REGIONS),
            "expected": expected,
            "observed": observed,
            "claim_edition": claim_edition,
            "crop_edition": crop_edition,
            "footprint": (left, top, right, bottom),
            "crop_rect": crop_rect,
            "crop": f"C{crop}",
            "palette": rng.choice(("sage", "rust", "lilac")),
        }
    return records


CATALOG = _catalog()


def _claim(box):
    row = CATALOG[box]
    return {
        "edition": row["claim_edition"],
        "region": row["region"],
        "motif": row["expected"],
        "xyxy": row["footprint"],
    }


def _crop(box):
    row = CATALOG[box]
    return {
        "crop": row["crop"],
        "edition": row["crop_edition"],
        "xyxy": row["crop_rect"],
    }


def _coverage(row):
    l, t, r, b = row["footprint"]
    x0, y0, x1, y1 = row["crop_rect"]
    if max(l, x0) >= min(r, x1) or max(t, y0) >= min(b, y1):
        return "outside"
    if x0 <= l and y0 <= t and r <= x1 and b <= y1:
        return "full"
    return "partial"


def _observe(box, crop, region):
    row = CATALOG[box]
    if (crop, region) != (row["crop"], row["region"]) or _coverage(row) != "full":
        return {"motif": "not readable"}
    return {"motif": row["observed"]}


def _edition(box):
    row = CATALOG[box]
    return {"imprint": row["crop_edition"], "palette": row["palette"]}


def _index(box):
    row = CATALOG[box]
    return {"files": [row["crop"]], "panel": "front"}


def _outcome(row):
    coverage = _coverage(row)
    if coverage != "full":
        return coverage
    if row["crop_edition"] != row["claim_edition"]:
        return "wrong_edition"
    return "support" if row["observed"] == row["expected"] else "contradiction"


def _cases(rng, count, *, outcome=None):
    pool = [
        box
        for box, row in CATALOG.items()
        if outcome is None or _outcome(row) == outcome
    ]
    for box in rng.sample(pool, count):
        yield {"box": box}


AUDIT = User(
    (
        "Does the filed front crop for {box} back its catalog motif claim? Check the claimed footprint and edition.",
        "Audit the registered art claim for {box} against its front crop. Is the claimed feature visible and from the right edition?",
        "Can we cite the front crop as evidence for {box}'s filed motif claim? Compare footprint and edition first.",
    )
)
CLAIM = Call("claim", box="{box}", save_as="claim")
CROP = Call("crop", box="{box}", save_as="crop")


def _audit(outcome, reply):
    reads = (CLAIM, CROP)
    if outcome in ("support", "contradiction"):
        reads += (
            Call("observe", box="{box}", crop="{crop.crop}", region="{claim.region}"),
        )
    return Task(
        outcome,
        ((AUDIT, *reads, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


BOX = Parameter(("box", "catalog_item"))
SCHEMA = Schema(
    "miniature_box_art_crop_claim_support",
    (
        Tool(
            "claim",
            ("read_motif_claim", "open_claim_card"),
            (
                "Read the claimed motif, edition and half-open xyxy footprint.",
                "Get the filed artwork assertion and its region bounds.",
            ),
            (BOX,),
        ),
        Tool(
            "crop",
            ("read_crop_bounds", "front_crop_meta"),
            (
                "Get front crop ID, edition and half-open xyxy bounds.",
                "Read coverage and edition of the front crop.",
            ),
            (BOX,),
        ),
        Tool(
            "observe",
            ("inspect_crop_motif", "read_visible_mark"),
            (
                "Read the observed motif in a named crop region.",
                "Inspect the mark on a specific crop.",
            ),
            (BOX, Parameter(("crop", "image_ref")), Parameter(("region", "art_area"))),
        ),
        Tool(
            "edition",
            ("read_crop_imprint", "inspect_front_colophon"),
            (
                "Read the front crop's imprint and palette.",
                "Get the crop's printed edition label and palette.",
            ),
            (BOX,),
        ),
        Tool(
            "index",
            ("list_art_files", "box_crop_index"),
            (
                "List a box entry's filed artwork references.",
                "Find the archived crop files by box.",
            ),
            (BOX,),
        ),
    ),
    (
        _audit(
            "support",
            "Supports the claim: the {claim.edition} crop covers the {claim.region} and shows a {result.motif}.",
        ),
        _audit(
            "contradiction",
            "Contradicts the claim: the {claim.edition} crop covers the {claim.region} but shows a {result.motif}, not a {claim.motif}.",
        ),
        _audit(
            "outside",
            "The {claim.region} is outside the crop. Crop edition: {crop.edition}; claim edition: {claim.edition}. No motif comparison is possible.",
        ),
        _audit(
            "partial",
            "The crop only partly covers the {claim.region}. Crop edition: {crop.edition}; claim edition: {claim.edition}. The motif claim remains unverified.",
        ),
        _audit(
            "wrong_edition",
            "The crop covers the footprint, but is {crop.edition}, not {claim.edition}. It cannot settle this edition's claim.",
        ),
        Task(
            "filed_claim",
            (
                (
                    User(
                        (
                            "What motif and edition does the card for {box} claim?",
                            "Recite the filed art assertion for {box}; no image check.",
                            "What's the registered motif for {box}, and which edition does it describe?",
                        )
                    ),
                    CLAIM,
                    Assistant(
                        (
                            "The {claim.edition} card claims a {claim.motif} in the {claim.region} (xyxy {claim.xyxy}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "crop_bounds",
            (
                (
                    User(
                        (
                            "How much of the front is captured for {box}? Give its recorded bounds.",
                            "Read the front crop bounds for {box}; don't judge the art.",
                            "Which rectangle and edition does the front crop for {box} cover?",
                        )
                    ),
                    CROP,
                    Assistant(
                        (
                            "Crop {crop.crop} is {crop.edition} and covers xyxy {crop.xyxy} (end edges excluded).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "imprint",
            (
                (
                    User(
                        (
                            "Read the imprint and palette on the {box} crop.",
                            "What edition label and palette are printed on the {box} crop?",
                            "For the front scan of {box}, give me the ink palette and colophon edition.",
                        )
                    ),
                    Call("edition", box="{box}"),
                    Assistant(
                        (
                            "The imprint is {result.imprint}; the palette is {result.palette}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unscoped",
            (
                (
                    User(
                        (
                            "Find the archived crop for {box}; I haven't picked a claim to cite yet.",
                            "Pull the art file reference for {box}. Hold off judging any motif.",
                            "Which file can I open for {box}? No claim assessment until I pick a scope.",
                        )
                    ),
                    Call("index", box="{box}"),
                    Assistant(
                        (
                            "Filed {result.panel} artwork: {result.files}. No motif assessment made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "claim": (direct_case, _claim),
    "crop": (direct_case, _crop),
    "observe": (direct_case, _observe),
    "edition": (direct_case, _edition),
    "index": (direct_case, _index),
}
