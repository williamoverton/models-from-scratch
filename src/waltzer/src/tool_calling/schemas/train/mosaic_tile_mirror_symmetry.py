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


COLORS = ("jade", "ochre", "ivory", "slate", "umber")


def _pattern(mosaic):
    rng = Random(f"mirror drawing:{mosaic}")
    return (
        rng.choice(("column", "row")),
        rng.randint(8, 12),
        (rng.randint(3, 5), rng.randint(3, 5)),
        rng.choice(COLORS),
    )


def _axis_text(direction, doubled):
    low = doubled // 2
    return (
        f"along {direction} {low}"
        if doubled % 2 == 0
        else f"between {direction}s {low} and {low + 1}"
    )


def _square(point):
    return f"{point[0]},{point[1]}"


def axis(mosaic):
    direction, doubled, source, tile = _pattern(mosaic)
    return {
        "axis": _axis_text(direction, doubled),
        "source": _square(source),
        "tile": tile,
    }


def mirror(mosaic):
    direction, doubled, (c, r), tile = _pattern(mosaic)
    point = (doubled - c, r) if direction == "column" else (c, doubled - r)
    return {"target": _square(point), "tile": tile}


def overlay(mosaic):
    direction, doubled, (c, r), _ = _pattern(mosaic)
    # The tracing sheet can have a registration error relative to the design grid.
    registration = Random(f"tracing sheet:{mosaic}").choice((0, 0, 0, 0, -1, 1))
    measured = [c, r]
    dim = 0 if direction == "column" else 1
    measured[dim] += doubled - 2 * measured[dim] + registration
    return {"mark": _square(measured)}


def inspect(mosaic, square):
    _, _, source, tile = _pattern(mosaic)
    if square == _square(source):
        return {"occupant": tile}
    rng = Random(f"installed tile:{mosaic}:{square}")
    occupant = rng.choice(
        ("empty", "empty", tile, rng.choice(tuple(c for c in COLORS if c != tile)))
    )
    return {"occupant": occupant}


def _disposition(mosaic, target, tile):
    if overlay(mosaic)["mark"] != target:
        return "mismatch"
    occupant = inspect(mosaic, target)["occupant"]
    if occupant == "empty":
        return "missing"
    return "duplicate" if occupant == tile else "collision"


def stage(mosaic, square, tile):
    if (
        mirror(mosaic) != {"target": square, "tile": tile}
        or _disposition(mosaic, square, tile) != "missing"
    ):
        return {"status": "not staged"}
    return {"pending_tile": f"{tile} at {square}"}


def cases(rng, count, disposition=None):
    for _ in range(count):
        while True:
            mosaic = f"MO-{rng.getrandbits(28):07x}"
            plan = mirror(mosaic)
            if (
                disposition is None
                or _disposition(mosaic, plan["target"], plan["tile"]) == disposition
            ):
                break
        yield {
            "mosaic": mosaic,
            "square": _square((rng.randint(1, 9), rng.randint(1, 9))),
        }


KEY = (Parameter(("mosaic", "board_ref")),)
SQUARE = Parameter(("square", "coord"))
MIRROR = Call("mirror", save_as="plan", mosaic="{mosaic}")
OVERLAY = Call("overlay", save_as="sheet", mosaic="{mosaic}")
OCCUPANT = Call("inspect", save_as="cell", mosaic="{mosaic}", square="{plan.target}")
FILL = User(
    (
        "For {mosaic}, stage its mirror tile only if plan and tracing agree and the square is empty.",
        "Finish the reflection for {mosaic}: confirm against the tracing sheet and stage only a missing tile.",
        "Can you stage the reflected tile on {mosaic} if the tracing confirms the target and nothing is there?",
    )
)

SCHEMA = Schema(
    "mosaic_tile_mirror_symmetry",
    (
        Tool(
            "axis",
            ("mirror_axis", "read_mosaic_pattern"),
            (
                "Read the axis and source tile; coordinates are column,row.",
                "Get the mirror line and original tile.",
            ),
            KEY,
        ),
        Tool(
            "mirror",
            ("compute_reflection", "mirror_target"),
            (
                "Reflect the source across the design axis in column,row order.",
                "Calculate the matching tile and mirror square.",
            ),
            KEY,
        ),
        Tool(
            "overlay",
            ("read_tracing_mark", "overlay_mark"),
            (
                "Read the target mark on the independent tracing sheet.",
                "Get the observed reflection mark, column,row.",
            ),
            KEY,
        ),
        Tool(
            "inspect",
            ("inspect_tile_square", "mosaic_occupant"),
            (
                "Read installed tile or empty at one column,row square.",
                "Check which tile currently occupies a square.",
            ),
            (*KEY, SQUARE),
        ),
        Tool(
            "stage",
            ("stage_missing_tile", "draft_tile_placement"),
            (
                "Stage a verified matching tile in an empty mirror square.",
                "Queue a confirmed mirror tile; never replace existing tiles.",
            ),
            (*KEY, SQUARE, Parameter(("tile", "color"))),
        ),
    ),
    (
        Task(
            "read_axis",
            (
                (
                    User(
                        (
                            "Read the mirror line and source tile for {mosaic}.",
                            "Where is the axis on {mosaic} and what tile does it mirror?",
                            "I need the drawn axis and original tile for {mosaic}.",
                        )
                    ),
                    Call("axis", mosaic="{mosaic}"),
                    Assistant(
                        (
                            "The axis runs {result.axis}; source: {result.tile} at {result.source} (column,row).",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "design_only",
            (
                (
                    User(
                        (
                            "Calculate the intended reflection for {mosaic}; don't stage a tile.",
                            "Give me the mirror square and tile from the drawing of {mosaic}, for review.",
                            "Where would the drawing for {mosaic} place the mirrored tile?",
                        )
                    ),
                    MIRROR,
                    Assistant(
                        (
                            "Design: {plan.tile} at {plan.target} (column,row). Nothing staged.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "read_tracing",
            (
                (
                    User(
                        (
                            "Where does the tracing sheet mark the target for {mosaic}?",
                            "Read the physical tracing mark for {mosaic}.",
                            "Give me the observed mirror mark for {mosaic}, not a calculation.",
                        )
                    ),
                    OVERLAY,
                    Assistant(("Tracing mark: {sheet.mark} (column,row).",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_square",
            (
                (
                    User(
                        (
                            "What's installed at column,row {square} on {mosaic}?",
                            "Check square {square} of {mosaic} for a tile.",
                            "Read the occupant of {square} (column,row) on {mosaic}.",
                        )
                    ),
                    Call("inspect", mosaic="{mosaic}", square="{square}"),
                    Assistant(("Square {square}: {result.occupant}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "stage_missing",
            (
                (
                    FILL,
                    MIRROR,
                    OVERLAY,
                    OCCUPANT,
                    Call(
                        "stage",
                        mosaic="{mosaic}",
                        square="{plan.target}",
                        tile="{plan.tile}",
                    ),
                    Assistant(
                        (
                            "The tracing matches and the square was empty. Staged {result.pending_tile}.",
                        )
                    ),
                ),
            ),
            partial(cases, disposition="missing"),
        ),
        Task(
            "duplicate",
            (
                (
                    FILL,
                    MIRROR,
                    OVERLAY,
                    OCCUPANT,
                    Assistant(
                        (
                            "The tracing matches, and {plan.target} already has the matching {cell.occupant} tile. Nothing staged.",
                        )
                    ),
                ),
            ),
            partial(cases, disposition="duplicate"),
        ),
        Task(
            "collision",
            (
                (
                    FILL,
                    MIRROR,
                    OVERLAY,
                    OCCUPANT,
                    Assistant(
                        (
                            "The tracing matches, but {plan.target} has {cell.occupant}, not {plan.tile}. Nothing staged or replaced.",
                        )
                    ),
                ),
            ),
            partial(cases, disposition="collision"),
        ),
        Task(
            "registration_mismatch",
            (
                (
                    FILL,
                    MIRROR,
                    OVERLAY,
                    Assistant(
                        (
                            "The plan points to {plan.target}, but the tracing marks {sheet.mark}. Nothing staged.",
                        )
                    ),
                ),
            ),
            partial(cases, disposition="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("axis", axis),
        ("mirror", mirror),
        ("overlay", overlay),
        ("inspect", inspect),
        ("stage", stage),
    )
}
