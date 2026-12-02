"""Transfer an image calibration only across a verified isotropic resize."""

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


BRANCHES = ("no_trace", "anisotropic", "missing_bar", "disagrees", "verified")
RATIOS = (50, 75, 80, 125, 150)
BARS = ("strip A", "card B", "rule C", "bar D")


def _records():
    rng = Random(48117)
    keys = iter(rng.sample(range(1000, 10000), len(BRANCHES) * 224))
    records = {}
    for branch in BRANCHES:
        for _ in range(224):
            source_scale = rng.choice((20, 40, 60, 80, 100))
            x = rng.choice(RATIOS)
            y = (
                rng.choice([ratio for ratio in RATIOS if ratio != x])
                if branch == "anisotropic"
                else x
            )
            bar = rng.choice(BARS)
            source = {"px_per_mm": source_scale, "bar": bar}
            lineage = (
                {
                    "status": rng.choice(
                        (
                            "export log absent",
                            "vertical factor missing",
                            "parent image unverified",
                        )
                    )
                }
                if branch == "no_trace"
                else {"x_pct": x, "y_pct": y}
            )
            length_mm = rng.choice((5, 10, 15, 20))
            width_px = length_mm * source_scale * x // 100
            if branch == "disagrees":
                width_px += length_mm * rng.choice((-4, -2, 2, 4))
            check = (
                {
                    "status": rng.choice(
                        (
                            "bar cropped out",
                            "bar endpoints blurred",
                            "bar label illegible",
                        )
                    )
                }
                if branch == "missing_bar"
                else {"span_px": width_px, "length_mm": length_mm}
            )
            records[f"IM-{next(keys)}"] = {
                "source": source,
                "lineage": lineage,
                "check": check,
                "existing": rng.choice(
                    (
                        "no rendition scale",
                        "source scale shown in provenance only",
                        "display size note in pixels only",
                    )
                ),
            }
    return records


RECORDS = _records()


def _source(ref):
    return RECORDS[ref]["source"]


def _lineage(ref):
    return RECORDS[ref]["lineage"]


def _measure(ref, bar):
    row = RECORDS[ref]
    if row["source"]["bar"] != bar:
        return {"status": "bar not identified"}
    check = row["check"]
    if "status" in check:
        return check
    return {**check, "px_per_mm": check["span_px"] // check["length_mm"]}


def _existing(ref):
    return {"annotation": RECORDS[ref]["existing"]}


def _branch(ref):
    lineage = _lineage(ref)
    if "status" in lineage:
        return "no_trace"
    if lineage["x_pct"] != lineage["y_pct"]:
        return "anisotropic"
    source = _source(ref)
    check = _measure(ref, source["bar"])
    if "status" in check:
        return "missing_bar"
    return (
        "verified"
        if source["px_per_mm"] * lineage["x_pct"] == check["px_per_mm"] * 100
        else "disagrees"
    )


def _annotate(ref, px_per_mm):
    if _branch(ref) != "verified":
        return {"status": "refused"}
    check = _measure(ref, _source(ref)["bar"])
    if px_per_mm != str(check["px_per_mm"]):
        return {"status": "refused"}
    return {"rendition_px_per_mm": int(px_per_mm)}


def _cases(rng, count, *, branch=None):
    refs = [ref for ref in RECORDS if branch is None or _branch(ref) in branch]
    for ref in rng.sample(refs, count):
        source, lineage = _source(ref), _lineage(ref)
        yield {
            "ref": ref,
            "predicted": source["px_per_mm"] * lineage.get("x_pct", 100) // 100,
        }


REQUEST = User(
    (
        "For {ref}, save a scalar rendition scale only if the documented resize is uniform and the rendition's bar measurement agrees with the derived scale. Don't alter the source calibration.",
        "Can you label the derivative image for {ref} in px/mm? Do it only with complete equal-axis resize ratios and a matching independent bar check; leave the source note intact.",
        "Transfer the calibration for {ref} only if the resize log supports one scale and the bar on the output confirms it. Otherwise leave the rendition unlabeled; preserve the source scale.",
    )
)


def _transfer(branch, reply):
    trace = [
        REQUEST,
        Call("source", ref="{ref}", save_as="original"),
        Call("lineage", ref="{ref}", save_as="resize"),
    ]
    if branch not in ("no_trace", "anisotropic"):
        trace.append(
            Call("measure", ref="{ref}", bar="{original.bar}", save_as="bar_check")
        )
    if branch == "verified":
        trace.append(Call("annotate", ref="{ref}", px_per_mm="{bar_check.px_per_mm}"))
    return Task(
        branch, ((*trace, Assistant((reply,))),), partial(_cases, branch=(branch,))
    )


def _read(task, tool, prompts, reply, *, branch=None):
    return Task(
        task,
        ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),),
        partial(_cases, branch=branch),
    )


LOG = (
    "Read the resize history for {ref}. Which axis factors are documented, if any? Don't annotate.",
    "What does the export log establish about scaling on {ref}? Just read the record.",
    "Look up the recorded resize on {ref}, not a new scale annotation.",
)
REF = Parameter(("ref", "image_key"))
SCHEMA = Schema(
    id="tile_rubbing_image_scale_annotation_applicability",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_source_calibration", "original_image_scale"),
            (
                "Read the original's px/mm and calibration bar ID.",
                "Get scale evidence scoped to the source image.",
            ),
            (REF,),
        ),
        Tool(
            "lineage",
            ("read_rendition_resize", "resize_lineage"),
            (
                "Read documented width and height as percentages of source, or a trace gap.",
                "Fetch the verified source-to-rendition resize ratios in percent.",
            ),
            (REF,),
        ),
        Tool(
            "measure",
            ("measure_rendition_bar", "check_output_scale_bar"),
            (
                "Read px/mm measured directly from the named bar on the rendition.",
                "Get an independent rendition scale from the visible calibration bar.",
            ),
            (REF, Parameter(("bar", "scale_marker"))),
        ),
        Tool(
            "existing",
            ("read_rendition_annotation", "existing_scale_label"),
            (
                "Read the existing rendition annotation without recalibrating.",
                "Look up the catalog's current display-scale note.",
            ),
            (REF,),
        ),
        Tool(
            "annotate",
            ("save_rendition_scale", "file_output_calibration"),
            (
                "Save verified scalar px/mm on the rendition only.",
                "Add an image scale to the derivative, not the original.",
            ),
            (REF, Parameter(("px_per_mm", "rendition_scale"))),
        ),
    ),
    tasks=(
        _transfer(
            "no_trace",
            "The resize isn't fully traced: {resize.status}. {original.px_per_mm} px/mm remains a source-only fact. I didn't label the rendition.",
        ),
        _transfer(
            "anisotropic",
            "Width is {resize.x_pct}% and height {resize.y_pct}% of source, so one scale wouldn't apply. The source stays at {original.px_per_mm} px/mm; no rendition label added.",
        ),
        _transfer(
            "missing_bar",
            "The resize predicts {predicted} px/mm, but the independent check failed: {bar_check.status}. I didn't annotate the rendition.",
        ),
        _transfer(
            "disagrees",
            "The resize predicts {predicted} px/mm but the rendition bar gives {bar_check.px_per_mm}. I didn't label the rendition or change the source.",
        ),
        _transfer(
            "verified",
            "The {resize.x_pct}% uniform resize and the bar both give {result.rendition_px_per_mm} px/mm. I annotated only the rendition.",
        ),
        _read(
            "log_gap",
            "lineage",
            LOG,
            "The resize history has a gap: {result.status}.",
            branch=("no_trace",),
        ),
        _read(
            "log_ratios",
            "lineage",
            LOG,
            "The log gives {result.x_pct}% width and {result.y_pct}% height relative to the source.",
            branch=tuple(b for b in BRANCHES if b != "no_trace"),
        ),
        _read(
            "get_existing",
            "existing",
            (
                "Read the current rendition scale annotation for {ref}. Don't calculate a new one.",
                "What's already printed as a scale note on the rendition record for {ref}?",
                "Look up the existing display annotation on {ref}, without measuring a bar.",
            ),
            "Existing rendition annotation: {result.annotation}.",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("source", _source),
        ("lineage", _lineage),
        ("measure", _measure),
        ("existing", _existing),
        ("annotate", _annotate),
    )
}
