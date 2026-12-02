"""Calculate documented footprint coverage; give no textile repair advice."""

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

OUTCOMES = ("exact", "unmarked", "conflict", "split")


def _fixtures():
    rng = Random(42072)
    ids = iter(rng.sample(range(10000, 99999), 4000))
    sketches, overlays = {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(230):
            sketch, overlay = f"SK-{next(ids)}", f"OV-{next(ids)}"
            a, b = rng.randint(20, 85), rng.randint(20, 85)
            cap = rng.randint(max(a, b) + 8, 158)
            lo, hi = max(0, a + b - cap), min(a, b)
            plotted = rng.choice((lo, hi, rng.randint(lo + 1, hi - 1)))
            counted = plotted
            if outcome == "conflict":
                counted = rng.choice([n for n in range(lo, hi + 1) if n != plotted])
            elif outcome == "unmarked":
                plotted, counted = rng.choice(
                    ((None, counted), (plotted, None), (None, None))
                )
            side = rng.choice(("face", "reverse"))
            other = (
                ("reverse" if side == "face" else "face")
                if outcome == "split"
                else side
            )
            unit = rng.choice(("cm²", "grid squares"))
            sketches[sketch] = (a, b, cap, side, other, unit, overlay)
            overlays[overlay] = (sketch, plotted, counted)
            pools[outcome].append(sketch)
    return sketches, overlays, pools


SKETCHES, OVERLAYS, POOLS = _fixtures()


def _areas(sketch):
    a, b, _, _, _, unit, _ = SKETCHES[sketch]
    return {"A": a, "B": b, "unit": unit}


def _overlay(overlay):
    _, plotted, counted = OVERLAYS[overlay]
    return {
        "tracing": plotted if plotted is not None else "not marked",
        "square count": counted if counted is not None else "not recorded",
    }


def _frame(sketch):
    _, _, cap, side, other, unit, _ = SKETCHES[sketch]
    return {"A": side, "B": other, "frame area": cap, "unit": unit}


def _index(sketch):
    return {"overlay": SKETCHES[sketch][6]}


def _union(sketch, overlay):
    a, b, cap, side, other, unit, attached = SKETCHES[sketch]
    owner, plotted, counted = OVERLAYS[overlay]
    if owner != sketch or overlay != attached:
        return {"reason": "overlay belongs to a different sketch"}
    if side != other:
        return {"reason": f"A is on the {side}, B on the {other}"}
    if plotted == counted and plotted is not None:
        return {"union": a + b - plotted, "overlap": plotted, "unit": unit}
    return {
        "lower": max(a, b),
        "upper": min(a + b, cap),
        "unit": unit,
        "reason": "one or both overlap readings are missing"
        if None in (plotted, counted)
        else f"overlap readings disagree ({plotted} vs {counted})",
    }


def _cases(rng, count, *, outcome=None):
    ids = sum(POOLS.values(), []) if outcome is None else POOLS[outcome]
    for sketch in rng.sample(ids, count):
        yield {"sketch": sketch, "overlay_ref": SKETCHES[sketch][6]}


COVERAGE = User(
    (
        "For sketch {sketch}, how much area is covered by A or B? Give bounds if exact coverage isn't supported.",
        "What does {sketch} support for the combined footprint, without counting overlap twice?",
        "Use the archive evidence for {sketch} to report the union area, or explain what's known if it isn't exact.",
    )
)
FINDINGS = {
    "exact": "The union is {result.union} {result.unit}, with {result.overlap} {result.unit} counted only once.",
    "unmarked": "Only {result.lower}–{result.upper} {result.unit} is supported: {result.reason}.",
    "conflict": "Only {result.lower}–{result.upper} {result.unit} is supported: {result.reason}.",
    "split": "No shared footprint is supported: {result.reason}. The two areas are separate.",
}


def _coverage(outcome):
    return Task(
        f"coverage_{outcome}",
        (
            (
                COVERAGE,
                Call("index", sketch="{sketch}", save_as="link"),
                Call("union", sketch="{sketch}", overlay="{link.overlay}"),
                Assistant((FINDINGS[outcome],)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


SKETCH = Parameter(("sketch", "drawing_ref"))
OVERLAY = Parameter(("overlay", "overlap_sheet"))
SCHEMA = Schema(
    id="textile_repair_patch_coverage_evidence_union",
    offer_all_tools=True,
    tools=(
        Tool(
            "areas",
            ("footprint_areas", "read_area_tallies"),
            (
                "Read A and B's individual area measurements.",
                "Retrieve each footprint size without combining them.",
            ),
            (SKETCH,),
        ),
        Tool(
            "overlay",
            ("overlap_sources", "read_overlap_sheet"),
            (
                "Read the traced overlap and independent square count.",
                "Get raw overlap readings from the overlay.",
            ),
            (OVERLAY,),
        ),
        Tool(
            "frame",
            ("sketch_frame", "read_grid_extent"),
            (
                "Read the sides and area of the drawing frame.",
                "Show the footprint sides, frame capacity, and units.",
            ),
            (SKETCH,),
        ),
        Tool(
            "index",
            ("linked_overlay", "find_overlap_reference"),
            (
                "Find the overlay filed for a sketch.",
                "Resolve a drawing's overlap-sheet reference.",
            ),
            (SKETCH,),
        ),
        Tool(
            "union",
            ("supported_union", "calculate_coverage"),
            (
                "Combine areas using a linked overlay, with bounds for uncertain overlap.",
                "Compute supported union or bounds from compatible sketch evidence.",
            ),
            (SKETCH, OVERLAY),
        ),
    ),
    tasks=(
        *(_coverage(outcome) for outcome in OUTCOMES),
        Task(
            "individual_areas",
            (
                (
                    User(
                        (
                            "For {sketch}, read the individual A and B area tallies, not their total.",
                            "How big is each footprint on {sketch}? Keep the two readings separate.",
                            "Give me the measured area for A and for B on {sketch}; don't combine them.",
                        )
                    ),
                    Call("areas", sketch="{sketch}"),
                    Assistant(
                        ("A: {result.A}; B: {result.B} (both in {result.unit}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_overlap",
            (
                (
                    User(
                        (
                            "Read the original overlap observations for {overlay_ref}, without reconciling them.",
                            "What does {overlay_ref} list for the tracing and the independent count?",
                            "Show both overlap readings on {overlay_ref} exactly as recorded, not the combined footprint.",
                        )
                    ),
                    Call("overlay", overlay="{overlay_ref}"),
                    Assistant(
                        (
                            "Tracing: {result.tracing}; independent count: {result.square count}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "frame_scope",
            (
                (
                    User(
                        (
                            "On {sketch}, which side is each outline on, and how big is the frame?",
                            "Read the frame area and side labels for {sketch} before we talk coverage.",
                            "Show the documented sides and frame capacity on drawing {sketch}, without a union calculation.",
                        )
                    ),
                    Call("frame", sketch="{sketch}"),
                    Assistant(
                        (
                            "A: {result.A}; B: {result.B}. Frame area: {result.frame area} {result.unit}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "areas": (direct_case, _areas),
    "overlay": (direct_case, _overlay),
    "frame": (direct_case, _frame),
    "index": (direct_case, _index),
    "union": (direct_case, _union),
}
