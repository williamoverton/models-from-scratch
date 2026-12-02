"""Distinguish geometry scale from effective stroke, marker, and corner sizes."""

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


def _profile(file):
    rng = Random(f"svg/source/{file}")
    return {
        "width": rng.randrange(48, 96),
        "stroke": rng.randrange(2, 6),
        "marker": rng.randrange(7, 15),
        "radius": rng.randrange(4, 12),
        "editable": rng.choice(("yes", "yes", "no")),
    }


def _marker_units(file):
    rng = Random(f"svg/marker/{file}")
    return {"markerUnits": rng.choice(("strokeWidth", "userSpaceOnUse"))}


def _sizes(source, factor, styles):
    return (
        source["width"] * factor,
        *(source[key] * styles for key in ("stroke", "marker", "radius")),
    )


def _display(sizes):
    return "/".join(map(str, sizes))


def _preview(file, factor, style):
    factor = int(factor)
    width, stroke, marker, radius = _sizes(
        _profile(file), factor, factor if style == "scale" else 1
    )
    return {"width": width, "stroke": stroke, "marker": marker, "radius": radius}


def _write_variant(file, factor, style):
    if _profile(file)["editable"] != "yes":
        return {"status": "no editable source"}
    return {"variant": f"{file}.{factor}x.{style}", "status": "saved"}


def _readback(variant):
    file, scale, style = variant.rsplit(".", 2)
    factor = int(scale.removesuffix("x"))
    source = _profile(file)
    expected = _sizes(source, factor, factor if style == "scale" else 1)
    # Read the saved variant's effective sizes and node types, not its receipt.
    # A bad marker serialization can apply the wrong scaling rule.
    rng = Random(f"svg/scan/{variant}")
    scales_paint = style == "scale"
    marker_scaled = scales_paint != (rng.randrange(5) == 0)
    paint_scale = factor if scales_paint else 1
    observed = (
        source["width"] * factor,
        source["stroke"] * paint_scale,
        source["marker"] * (factor if marker_scaled else 1),
        source["radius"] * paint_scale,
    )
    editable = source["editable"] == "yes" and rng.randrange(8) != 0
    original_digest = Random(f"svg/original/{file}").getrandbits(64)
    reopened_digest = original_digest ^ (1 if rng.randrange(11) == 0 else 0)
    unchanged = original_digest == reopened_digest
    return {
        "expected": _display(expected),
        "observed": _display(observed),
        "editable": "yes" if editable else "no",
        "source": "unchanged" if unchanged else "different",
        "check": "passes"
        if expected == observed and editable and unchanged
        else "fails",
    }


def _cases(rng, count, *, editable=None):
    while count:
        file = f"{rng.choice(('waymark', 'badge', 'callout', 'panel'))}-{rng.randrange(1000, 100000)}"
        if editable is not None and _profile(file)["editable"] != editable:
            continue
        yield {
            "file": file,
            "factor": str(rng.choice((2, 3, 4))),
            "style": rng.choice(("keep", "scale")),
        }
        count -= 1


FILE = Parameter(("file", "svg"))
FACTOR = Parameter(("factor", "multiplier"))
STYLE = Parameter(("style", "paint_policy"))
HANDOFF = User(
    (
        "For {file}, make an editable variant at {factor}x geometry if the source is editable. Stroke, marker and radius policy: {style}. Verify the variant and keep the original.",
        "Scale {file} geometry {factor}x in a separate editable SVG, using '{style}' for stroke, marker and radii. Do it only if the source is editable, then check what was saved and leave the source alone.",
        "Please save and verify an editable {factor}x geometry copy of {file}; use {style} for stroke, marker and corner sizes. If there's no editable source, don't make a copy.",
    )
)


SCHEMA = Schema(
    id="svg_stroke_scaling_handoff",
    tools=(
        Tool(
            "profile",
            ("svg_metrics", "read_vector"),
            (
                "Read original dimensions, paint sizes and editability.",
                "Inspect SVG width, stroke, marker, radius and editability.",
            ),
            (FILE,),
        ),
        Tool(
            "units",
            ("marker_units", "inspect_arrow_units"),
            (
                "Read the SVG markerUnits attribute.",
                "Identify the marker's coordinate system.",
            ),
            (FILE,),
        ),
        Tool(
            "preview",
            ("scale_preview", "estimate_svg_sizes"),
            (
                "Calculate SVG sizes after scaling; style is keep or scale.",
                "Dry-run geometry and paint sizing without writing SVG.",
            ),
            (FILE, FACTOR, STYLE),
        ),
        Tool(
            "write",
            ("save_scaled_svg", "write_editable_copy"),
            (
                "Write a separate editable scaled SVG; style is keep or scale.",
                "Create a scaled variant without overwriting its SVG source.",
            ),
            (FILE, FACTOR, STYLE),
        ),
        Tool(
            "scan",
            ("verify_svg", "rescan_variant"),
            (
                "Compare saved sizes, editability and original integrity.",
                "Measure the saved variant and check the source digest.",
            ),
            (Parameter(("variant", "copy")),),
        ),
    ),
    tasks=(
        Task(
            "source-metrics",
            (
                (
                    User(
                        (
                            "Read the current width, stroke, rendered marker and corner radius of {file}. Is it editable?",
                            "Before scaling, what are the original geometry width and paint sizes for {file}, and can I edit them?",
                            "I need the source measurements and editability for {file}, not a copy.",
                        )
                    ),
                    Call("profile", file="{file}"),
                    Assistant(
                        (
                            "Source width {result.width} px, stroke {result.stroke} px, marker {result.marker} px and radius {result.radius} px. Editable: {result.editable}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "marker-binding",
            (
                (
                    User(
                        (
                            "Does the marker in {file} use stroke-width units or user-space units?",
                            "Read markerUnits in {file}; I need the marker's coordinate system, not its size.",
                            "Tell me the marker unit setting for {file}, without modifying the SVG.",
                        )
                    ),
                    Call("units", file="{file}"),
                    Assistant(("The SVG uses markerUnits={result.markerUnits}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview-sizes",
            (
                (
                    User(
                        (
                            "Dry-run {factor}x geometry for {file}. Stroke, marker and corner policy: {style}. Give me the resulting sizes; don't save.",
                            "What sizes would {file} have at {factor}x geometry with '{style}' for strokes, markers and radii? Just a preview.",
                            "No new SVG yet. Estimate width, stroke, marker and radius for {file} at {factor}x with paint policy {style}.",
                        )
                    ),
                    Call("preview", file="{file}", factor="{factor}", style="{style}"),
                    Assistant(
                        (
                            "Preview: {result.width} px wide, {result.stroke} px stroke, {result.marker} px marker and {result.radius} px radius. No file was written.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verified-editable-copy",
            (
                (
                    HANDOFF,
                    Call("profile", save_as="baseline", file="{file}"),
                    Call(
                        "write",
                        save_as="saved",
                        file="{file}",
                        factor="{factor}",
                        style="{style}",
                    ),
                    Call("scan", variant="{saved.variant}"),
                    Assistant(
                        (
                            "Saved {saved.variant}; verification {result.check}. Width/stroke/marker/radius: {result.observed} px, expected {result.expected}. Editable: {result.editable}. Source: {result.source}.",
                        )
                    ),
                ),
            ),
            partial(_cases, editable="yes"),
        ),
        Task(
            "no-editable-source",
            (
                (
                    HANDOFF,
                    Call("profile", file="{file}"),
                    Assistant(
                        (
                            "No copy was made. This source lacks editable geometry; an editable original is needed for the handoff.",
                        )
                    ),
                ),
            ),
            partial(_cases, editable="no"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "profile": (direct_case, _profile),
    "units": (direct_case, _marker_units),
    "preview": (direct_case, _preview),
    "write": (direct_case, _write_variant),
    "scan": (direct_case, _readback),
}
