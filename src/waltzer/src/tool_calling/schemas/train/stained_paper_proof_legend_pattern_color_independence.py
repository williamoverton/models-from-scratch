"""Keep monochrome hatch identity separate from historical and current color evidence."""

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


def _records():
    rng = Random(47281)
    marks = (
        "fine slants",
        "cross grid",
        "parallel arcs",
        "short dashes",
        "broken rings",
        "even dots",
    )
    designs = ("awning", "wash", "inlay", "veil", "border", "screen")
    colors = ("ultramarine", "saffron", "umber", "sage", "plum", "vermilion")
    outcomes = (
        list(
            product(
                ("clear", "unkeyed", "ambiguous", "illegible"),
                ("same", "changed", "history_only", "current_only", "neither"),
            )
        )
        * 45
    )
    rng.shuffle(outcomes)
    ids = iter(rng.sample(range(1000, 9999), len(outcomes) * 3))
    for clarity, coverage in outcomes:
        proof, crop, legend = (str(next(ids)) for _ in range(3))
        piece = rng.choice(("arch", "frieze", "wing", "flap", "beak", "tail"))
        key = dict(zip(marks, rng.sample(designs, len(designs))))
        mark, alternate = rng.sample(marks, 2)
        if clarity == "unkeyed":
            del key[mark]
        observed = {
            "clear": mark,
            "unkeyed": mark,
            "ambiguous": f"{mark} or {alternate}",
            "illegible": rng.choice(("merged ink", "blurred lines", "blank patch")),
        }[clarity]
        old, new = rng.sample(colors, 2)
        archive = (
            "no piece-specific record"
            if coverage in ("current_only", "neither")
            else old
        )
        current = (
            "no calibrated swatch"
            if coverage in ("history_only", "neither")
            else old
            if coverage == "same"
            else new
        )
        printed = dict(zip(marks, rng.sample(colors, len(colors))))
        yield (
            proof,
            (
                clarity,
                coverage,
                piece,
                crop,
                legend,
                observed,
                key,
                printed,
                archive,
                current,
            ),
        )


_PROOFS = dict(_records())
_KEYS = {row[4]: (row[6], row[7]) for row in _PROOFS.values()}


def _mono(proof, piece):
    clarity, _, exact, crop, legend, observed, *_ = _PROOFS[proof]
    if exact != piece:
        return {"status": "piece not found"}
    quality = {
        "clear": "distinct",
        "unkeyed": "distinct",
        "ambiguous": "two readings",
        "illegible": "unreadable",
    }
    return {"crop": crop, "key": legend, "reading": quality[clarity], "mark": observed}


def _key(legend, mark):
    key, printed = _KEYS[legend]
    if mark not in key:
        return {"hatch": "no exact entry"}
    return {"hatch": key[mark], "example_ink": printed[mark]}


def _archive(proof, piece):
    row = _PROOFS[proof]
    return {"original": row[8]} if piece == row[2] else {"status": "piece not found"}


def _swatch(proof, piece):
    row = _PROOFS[proof]
    return {"current": row[9]} if piece == row[2] else {"status": "piece not found"}


def _save(proof, piece, crop, hatch):
    clarity, _, exact, evidence, _, mark, key, *_ = _PROOFS[proof]
    if (
        (piece, crop) != (exact, evidence)
        or clarity != "clear"
        or mark not in key
        or key[mark] != hatch
    ):
        return {"status": "rejected"}
    return {"status": "hatch recorded"}


def _cases(rng, count, *, clarity=None, coverage=None):
    keys = [
        proof
        for proof, row in _PROOFS.items()
        if (clarity is None or row[0] == clarity)
        and (coverage is None or row[1] == coverage)
    ]
    return (
        {"proof": proof, "piece": _PROOFS[proof][2]}
        for proof in rng.sample(keys, count)
    )


PROOF = Parameter(("proof", "paper_sheet"))
PIECE = Parameter(("piece", "paper_region"))
MONO = Call("mono", proof="{proof}", piece="{piece}", save_as="crop")
KEY = Call("key", legend="{crop.key}", mark="{crop.mark}", save_as="entry")
ARCHIVE = Call("archive", proof="{proof}", piece="{piece}", save_as="original")
SWATCH = Call("swatch", proof="{proof}", piece="{piece}", save_as="present")
SAVE = Call(
    "save", proof="{proof}", piece="{piece}", crop="{crop.crop}", hatch="{entry.hatch}"
)
TAG = User(
    (
        "On {proof}, tag the {piece}'s hatch only if the monochrome crop gives one mark and the key names it exactly. Leave all color fields alone.",
        "Identify and save the keyed pattern on {proof}'s {piece} if the gray image resolves it unambiguously. Don't enter a color.",
        "If the {piece} on {proof} has a single readable hatch with an exact legend match, record that hatch. Otherwise leave it blank; no color edits.",
    )
)
COMPARE = User(
    (
        "Did the {piece} on {proof} change color? Compare the original record with the current calibrated swatch, not the hatch legend.",
        "For {proof}'s {piece}, check whether the archival color matches the present measurement. Say when either witness is missing.",
        "Can we tell whether the {piece} has kept its original color on {proof}? Use the piece's separate historical and current evidence.",
    )
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("mono", _mono),
        ("key", _key),
        ("archive", _archive),
        ("swatch", _swatch),
        ("save", _save),
    )
}
SCHEMA = Schema(
    "stained_paper_proof_legend_pattern_color_independence",
    (
        Tool(
            "mono",
            ("read_gray_hatch", "inspect_mono_crop"),
            (
                "Read marks and legibility in a monochrome crop.",
                "Find the observed hatch and linked legend on a gray scan.",
            ),
            (PROOF, PIECE),
        ),
        Tool(
            "key",
            ("lookup_hatch_key", "read_pattern_legend"),
            (
                "Decode one exact mark and show the legend's example ink.",
                "Find the keyed pattern for an observed mark, not the piece's color.",
            ),
            (Parameter(("legend", "key_ref")), Parameter(("mark", "exact_motif"))),
        ),
        Tool(
            "archive",
            ("read_original_color", "historical_ink_record"),
            (
                "Read piece-specific original color from the fabrication archive.",
                "Find an archival witness for the piece's historical hue.",
            ),
            (PROOF, PIECE),
        ),
        Tool(
            "swatch",
            ("read_current_swatch", "calibrated_piece_hue"),
            (
                "Read current color measured on the piece.",
                "Find its calibrated present-day swatch.",
            ),
            (PROOF, PIECE),
        ),
        Tool(
            "save",
            ("save_hatch_only", "tag_piece_pattern"),
            (
                "Save an exactly keyed hatch, without writing any color.",
                "Set the pattern metadata backed by the crop.",
            ),
            (
                PROOF,
                PIECE,
                Parameter(("crop", "scan_ref")),
                Parameter(("hatch", "pattern_name")),
            ),
        ),
    ),
    tuple(
        Task(
            f"tag_{clarity}",
            ((TAG, MONO, *calls, Assistant((answer,))),),
            partial(_cases, clarity=clarity),
        )
        for clarity, calls, answer in (
            (
                "clear",
                (KEY, SAVE),
                "Recorded {entry.hatch} as the hatch. The legend's {entry.example_ink} is example ink, not evidence of this piece's color.",
            ),
            (
                "unkeyed",
                (KEY,),
                "The crop shows {crop.mark}, but the key has no exact entry. I saved no hatch or color.",
            ),
            (
                "ambiguous",
                (),
                "The monochrome mark could be {crop.mark}. I left the hatch and color fields alone.",
            ),
            (
                "illegible",
                (),
                "The crop is unreadable ({crop.mark}). I didn't tag a hatch or infer a color.",
            ),
        )
    )
    + tuple(
        Task(
            f"compare_{coverage}",
            ((COMPARE, ARCHIVE, SWATCH, Assistant((answer,))),),
            partial(_cases, coverage=coverage),
        )
        for coverage, answer in (
            (
                "same",
                "The original record and the current swatch both name {original.original}. They report the same color.",
            ),
            (
                "changed",
                "The archive names {original.original}; the current swatch reads {present.current}. The observed color differs from the original record.",
            ),
            (
                "history_only",
                "The archive names {original.original}, but there is no calibrated current swatch. I can't tell if the color changed.",
            ),
            (
                "current_only",
                "The current swatch reads {present.current}, but there is no piece-specific original record. I can't determine a change.",
            ),
            (
                "neither",
                "There's no piece-specific original record or calibrated current swatch. The hatch can't establish whether the color changed.",
            ),
        )
    )
    + (
        Task(
            "current_only",
            (
                (
                    User(
                        (
                            "What color is the {piece} on {proof} now, by calibrated measurement?",
                            "Read the current swatch for {proof}'s {piece}; I don't need the original color.",
                            "Use today's actual measurement, not the hatch legend: what hue is {proof}'s {piece}?",
                        )
                    ),
                    SWATCH,
                    Assistant(("Current swatch: {present.current}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
