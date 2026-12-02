"""Decide which tabletop features belong in a cropped proof's printed index."""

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


OUTCOMES = ("unknown", "outside", "touching", "crossing", "disagrees", "indexed")


def _coverage(crop, extent):
    if extent is None:
        return "unknown"
    l, b, r, t = crop
    x, y, u, v = extent
    if l <= x < u <= r and b <= y < v <= t:
        return "inside"
    width, height = min(r, u) - max(l, x), min(t, v) - max(b, y)
    if min(width, height) < 0:
        return "outside"
    return "touching" if min(width, height) == 0 else "crossing"


def _sheets():
    rng = Random(59607)
    size = 240 * len(OUTCOMES)
    numbers = rng.sample(range(1000, 9900), size)
    origins = rng.sample(range(40 * 40), size)
    for index, (number, origin) in enumerate(zip(numbers, origins, strict=True)):
        scenario = OUTCOMES[index % len(OUTCOMES)]
        x, y = 40 + origin // 40, 40 + origin % 40
        w, h = rng.randrange(12, 25), rng.randrange(12, 25)
        crop = x, y, x + w, y + h
        a, b = rng.randrange(2, 6), rng.randrange(2, 6)
        interior = ((0, 0, a, b), (w - a, h - b, w, h), (2, 2, w - 2, h - 2))
        extent = rng.choice(
            {
                "unknown": (None,),
                "outside": ((w + a, 2, w + a + b, 5), (-a - b, 2, -a, 5)),
                "touching": ((w, a, w + b, a + b), (w, h, w + a, h + b), (-a, 2, 0, 5)),
                "crossing": ((w - a, 2, w + b, 5), (-a, 2, 2, 5), (2, h - b, 5, h + a)),
                "disagrees": interior,
                "indexed": interior,
            }[scenario]
        )
        if extent is not None:
            l, low, r, top = extent
            extent = x + l, y + low, x + r, y + top
            # Print inspection sees its own registered outline, which can shift during layout.
            if scenario == "disagrees":
                shift = rng.choice((w, -w))
            elif scenario == "indexed":
                shift = 0
            else:
                shift = rng.choice((0, 0, w, -w))
            observed = _coverage(
                crop, (extent[0] + shift, extent[1], extent[2] + shift, extent[3])
            )
        else:
            observed = rng.choice(("unknown", "inside", "crossing"))
        feature, mark = rng.choice(
            (
                ("Tea House", "cup"),
                ("Fox Den", "paw"),
                ("Kite Hill", "diamond"),
                ("Clock Garden", "gear"),
            )
        )
        yield (
            f"Q{number}",
            (
                crop,
                extent,
                observed,
                feature,
                mark,
                f"T{rng.randrange(100, 999)}",
                f"D{rng.randrange(100, 999)}",
                f"V{rng.randrange(100, 999)}",
            ),
        )


SHEETS = dict(_sheets())


def _box(rect):
    if rect is None:
        return "unmeasured"
    l, b, r, t = rect
    return f"x {l}–{r}, y {b}–{t}"


def _crop(sheet):
    crop, _, _, _, _, trim_ref, _, _ = SHEETS[sheet]
    return {"box": _box(crop), "ref": trim_ref}


def _extent(sheet, feature):
    _, extent, _, name, _, _, drawing_ref, _ = SHEETS[sheet]
    if feature != name or extent is None:
        return {"box": "unmeasured"}
    return {"box": _box(extent), "ref": drawing_ref}


def _inspect(sheet, feature):
    _, _, observed, name, _, _, _, proof_ref = SHEETS[sheet]
    if feature != name:
        return {"coverage": "unknown"}
    return {"coverage": observed, "ref": proof_ref}


def _legend(sheet, feature):
    return {"symbol": SHEETS[sheet][4] if feature == SHEETS[sheet][3] else "unlisted"}


def _outcome(sheet):
    crop, extent, observed, *_ = SHEETS[sheet]
    coverage = _coverage(crop, extent)
    if coverage != "inside":
        return coverage
    return "indexed" if observed == "inside" else "disagrees"


def _index(sheet, feature, trim, drawing, proof):
    _, _, _, name, _, trim_ref, drawing_ref, proof_ref = SHEETS[sheet]
    if _outcome(sheet) != "indexed" or (feature, trim, drawing, proof) != (
        name,
        trim_ref,
        drawing_ref,
        proof_ref,
    ):
        return {"status": "not indexed"}
    return {"status": "indexed", "feature": feature}


def _cases(rng, count, *, outcome=None):
    pool = [sheet for sheet in SHEETS if outcome is None or _outcome(sheet) == outcome]
    for sheet in rng.sample(pool, count):
        yield {"sheet": sheet, "feature": SHEETS[sheet][3]}


SHEET = Parameter(("sheet", "print_file"))
FEATURE = Parameter(("feature", "map_item"))
CROP = Call("crop", sheet="{sheet}", save_as="trim")
EXTENT = Call("extent", sheet="{sheet}", feature="{feature}", save_as="outline")
INSPECT = Call("inspect", sheet="{sheet}", feature="{feature}", save_as="inspection")
INDEX = User(
    (
        "Index {feature} on {sheet} only if its measured outline fits the trim and the press check independently confirms full coverage.",
        "For {sheet}, add {feature} to the crop index if the measured feature is wholly inside and the press proof agrees. If not, explain why.",
        "Check {feature} against the trim on {sheet}. Index it only with a complete fit and a matching press inspection.",
    )
)


def _index_task(outcome):
    trace = (INDEX, CROP, EXTENT)
    if outcome in ("indexed", "disagrees"):
        trace += (INSPECT,)
    if outcome == "indexed":
        trace += (
            Call(
                "index",
                sheet="{sheet}",
                feature="{feature}",
                trim="{trim.ref}",
                drawing="{outline.ref}",
                proof="{inspection.ref}",
            ),
        )
    reply = {
        "unknown": "No measured outline is on file for {feature}. I left it out of the index.",
        "outside": "{feature} is outside the trim with a gap, so I left it out of the index.",
        "touching": "{feature} touches the trim but has no area inside it. No entry.",
        "crossing": "The trim clips {feature}. It's partly visible, not a complete fit, so no entry.",
        "disagrees": "The outline fits the trim, but the press inspection says {inspection.coverage}. No entry.",
        "indexed": "The outline and press proof both show full coverage. {result.feature}: {result.status}.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="tabletop_map_print_crop_index_coverage",
    offer_all_tools=True,
    tools=(
        Tool(
            "crop",
            ("read_trim_box", "get_print_crop"),
            (
                "Read the crop's rectangle in sheet units.",
                "Get the trim limits and reference.",
            ),
            (SHEET,),
        ),
        Tool(
            "extent",
            ("read_feature_outline", "get_drawn_bounds"),
            (
                "Read measured feature bounds in sheet units.",
                "Get the source drawing's feature extent, if measured.",
            ),
            (SHEET, FEATURE),
        ),
        Tool(
            "inspect",
            ("read_press_coverage", "get_proof_visibility"),
            (
                "Read independent press-proof coverage.",
                "Get the press check on feature visibility.",
            ),
            (SHEET, FEATURE),
        ),
        Tool(
            "legend",
            ("read_print_symbol", "get_feature_key"),
            (
                "Read the legend mark for a feature.",
                "Look up a feature's glyph, not its extent.",
            ),
            (SHEET, FEATURE),
        ),
        Tool(
            "index",
            ("add_crop_index_entry", "index_visible_feature"),
            (
                "Add a full-coverage feature using trim, drawing and proof refs.",
                "Index a feature confirmed wholly in trim.",
            ),
            (
                SHEET,
                FEATURE,
                Parameter(("trim", "crop_ref")),
                Parameter(("drawing", "extent_ref")),
                Parameter(("proof", "press_ref")),
            ),
        ),
    ),
    tasks=(
        *(_index_task(outcome) for outcome in OUTCOMES),
        Task(
            "crop_only",
            (
                (
                    User(
                        (
                            "What are {sheet}'s trim bounds?",
                            "Read the crop coordinates for {sheet}.",
                            "I just need the trim rectangle for {sheet} in sheet units.",
                        )
                    ),
                    CROP,
                    Assistant(("Trim {trim.ref}: {trim.box}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "extent_only",
            (
                (
                    User(
                        (
                            "Read the measured bounds for {feature} on {sheet}.",
                            "Get {feature}'s outline in sheet units from {sheet}.",
                            "What does the source drawing say about the size and location of {feature} on {sheet}?",
                        )
                    ),
                    EXTENT,
                    Assistant(("{feature} outline: {outline.box}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "What does the press check say about {feature} on {sheet}?",
                            "Read {sheet}'s proof visibility for {feature}.",
                            "Quote the press coverage finding for {feature} on {sheet}, without indexing it.",
                        )
                    ),
                    INSPECT,
                    Assistant(
                        (
                            "Press check {inspection.ref}: {feature} is classified {inspection.coverage}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "symbol_only",
            (
                (
                    User(
                        (
                            "What is the legend symbol for {feature} on {sheet}?",
                            "Read {feature}'s key glyph on {sheet}.",
                            "Which mark represents {feature} in {sheet}'s legend?",
                        )
                    ),
                    Call("legend", sheet="{sheet}", feature="{feature}"),
                    Assistant(("{feature} uses the {result.symbol} mark.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "crop": (direct_case, _crop),
    "extent": (direct_case, _extent),
    "inspect": (direct_case, _inspect),
    "legend": (direct_case, _legend),
    "index": (direct_case, _index),
}
