"""Estimate a planar dimension only when the calibrated scale applies at the target."""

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


DIMENSIONS = (
    "base width",
    "base length",
    "shield width",
    "crest height",
    "wheel diameter",
    "blade length",
    "door height",
    "plinth width",
    "banner width",
    "panel height",
)
QUALIFIER = "projected planar estimate"
RECTIFIED = "independent control points verify rectification of the reference plane"
MATCHED = "independent fiducials confirm the ruler's pixel scale at the target"
DIFFERENT = "independent fiducials show a different pixel scale at the target"
UNVERIFIED = "no rectification or target-scale check is documented"


def _fixtures():
    rng = Random(60933)
    modes = ["ready"] * 420 + [
        "offset",
        "unknown plane",
        "uncalibrated",
        "no spans",
        "obscured",
        "different scale",
        "unverified scale",
    ] * 60
    rng.shuffle(modes)
    photos = rng.sample(range(10000, 99999), len(modes))
    exports = rng.sample(range(10000, 99999), len(modes))
    used_planes, used_scales, used_spans = set(), set(), set()
    for photo, export, mode in zip(photos, exports, modes, strict=True):
        relation = {"offset": "different plane", "unknown plane": "not surveyed"}.get(
            mode, "coplanar"
        )
        while True:
            dimension = rng.choice(DIMENSIONS)
            # Survey precision is independent of whether its conclusion permits measurement.
            tolerance = rng.randrange(10, 151) / 100
            plane = (dimension, relation, tolerance)
            if plane not in used_planes:
                used_planes.add(plane)
                break
        status = "unverified" if mode == "uncalibrated" else "certified"
        while True:
            length_tenths = rng.randrange(100, 950)
            scale = (length_tenths / 10, status)
            if scale not in used_scales:
                used_scales.add(scale)
                break
        if mode == "different scale":
            projection_check = DIFFERENT
        elif mode == "unverified scale":
            projection_check = UNVERIFIED
        else:
            projection_check = rng.choice((RECTIFIED, MATCHED))
        pixel_basis = (
            "rectified image" if projection_check == RECTIFIED else "original image"
        )
        while True:
            ruler_px = rng.randrange(180, 1400)
            target_px = (
                None
                if mode == "no spans"
                else 0
                if mode == "obscured"
                else rng.randrange(110, 1200)
            )
            spans = (ruler_px, target_px)
            if spans not in used_spans:
                used_spans.add(spans)
                break
        estimate = None
        if relation == "different plane":
            note = f"The ruler is on a different plane. This image can't support a planar estimate of {dimension} with that ruler."
        elif relation == "not surveyed":
            note = f"Coplanarity for {dimension} was not surveyed; there is not enough evidence to estimate it."
        elif status != "certified":
            note = "The ruler span has a nominal length, but there is no certified calibration. No estimate."
        elif projection_check == DIFFERENT:
            note = f"The ruler is coplanar, but independent fiducials show a different pixel scale at {dimension}. No estimate."
        elif projection_check not in (RECTIFIED, MATCHED):
            note = f"Coplanarity alone doesn't show that the ruler scale applies to {dimension}. No verified rectification or target-scale check; no estimate."
        elif target_px is None:
            note = f"No pixel span was recorded for {dimension}; an estimate would be premature."
        elif target_px == 0:
            note = f"The {dimension} endpoints cannot be separated in this image (0 px); this frame cannot yield the estimate."
        else:
            # Work in integer tenths so exact half-ties consistently round up.
            tenths = (2 * length_tenths * target_px + ruler_px) // (2 * ruler_px)
            estimate = f"{tenths // 10}.{tenths % 10}"
            note = f"About {estimate} mm ({dimension}, projected planar estimate; not a 3-D measurement)."
        receipt = f"{rng.getrandbits(40):010x}"
        observed = (
            rng.choice(
                (
                    "same",
                    "same",
                    "wrong value",
                    "unqualified",
                    "stale receipt",
                    "absent",
                )
            )
            if estimate is not None
            else "absent"
        )
        displayed = (
            f"{float(estimate) + rng.choice((0.2, 0.5, 1.1)):.1f}"
            if observed == "wrong value"
            else estimate
        )
        marker = "unqualified" if observed == "unqualified" else QUALIFIER
        exported_receipt = (
            f"{rng.getrandbits(40):010x}" if observed == "stale receipt" else receipt
        )
        entry = (
            {
                "receipt": exported_receipt,
                "dimension": dimension,
                "mm": displayed,
                "kind": marker,
            }
            if observed != "absent"
            else {"entry": None}
        )
        # The viewer can lag behind or render a different annotation.
        yield (
            f"M-{photo}",
            {
                "plane": plane,
                "scale": scale,
                "spans": spans,
                "pixel_basis": pixel_basis,
                "projection_check": projection_check,
                "estimate": estimate,
                "note": note,
                "receipt": receipt,
                "export": f"X-{export}",
                "entry": entry,
            },
        )


PHOTOS = dict(_fixtures())
EXPORTS = {r["export"]: r["entry"] for r in PHOTOS.values()}


def _plane(photo):
    dimension, relation, tolerance = PHOTOS[photo]["plane"]
    return {"dimension": dimension, "relation": relation, "tolerance_mm": tolerance}


def _scale(photo):
    length, status = PHOTOS[photo]["scale"]
    return {"ruler_span_mm": length, "calibration": status}


def _spans(photo):
    r = PHOTOS[photo]
    ruler, target = r["spans"]
    return {
        "ruler_px": ruler,
        "target_px": target,
        "pixel_basis": r["pixel_basis"],
        "independent_projection_check": r["projection_check"],
    }


def _annotate(photo, dimension, estimate_mm):
    r = PHOTOS[photo]
    if r["estimate"] is None or (dimension, estimate_mm) != (
        r["plane"][0],
        r["estimate"],
    ):
        return {"accepted": False}
    return {"receipt": r["receipt"], "export": r["export"]}


def _read_export(export):
    return EXPORTS[export]


def _verification(record):
    annotation = record["entry"]
    if "receipt" not in annotation:
        return "No annotation is visible in the export; the write isn't verified."
    if annotation["receipt"] != record["receipt"]:
        return "The export has a different receipt; this write isn't verified."
    if annotation["mm"] != record["estimate"]:
        return f"The export shows {annotation['mm']} mm instead. The measurement isn't verified."
    if (annotation["dimension"], annotation["kind"]) != (record["plane"][0], QUALIFIER):
        return "The export doesn't show the qualified target dimension; the annotation isn't verified."
    return "The export matches the receipt, dimension, estimate and qualification."


def _cases(rng, count, *, ready=None):
    pool = [
        key
        for key, r in PHOTOS.items()
        if ready is None or (r["estimate"] is not None) == ready
    ]
    for photo in rng.sample(pool, count):
        r = PHOTOS[photo]
        dimension, relation, tolerance = r["plane"]
        length, calibration = r["scale"]
        ruler, target = r["spans"]
        yield {
            "photo": photo,
            "dimension": dimension,
            "relation": relation,
            "tolerance": tolerance,
            "length": length,
            "calibration": calibration,
            "ruler": ruler,
            "target": "not recorded" if target is None else f"{target} px",
            "pixel_basis": r["pixel_basis"],
            "estimate": r["estimate"],
            "note": r["note"],
            "check": _verification(r),
        }


PHOTO = Parameter(("photo", "image_ref"))
PLANE = Call("plane", photo="{photo}", save_as="survey")
SCALE = Call("scale", photo="{photo}", save_as="calibration_log")
SPANS = Call("spans", photo="{photo}", save_as="pixels")
APPLY = User(
    (
        "Annotate {photo} only if the ruler is coplanar and calibrated, both pixel spans are usable, and an independent check confirms rectification or that the scale applies at the target. Verify the export.",
        "For {photo}, save a qualified dimension only with a calibrated, coplanar ruler, usable pixel spans, and independent evidence of rectification or a matching target scale. Check the export.",
        "Write and verify an estimate on {photo} only with a proven same-plane calibrated ruler, valid pixel spans, and independently verified rectification or scale at the target.",
    )
)


def _task(name, steps, ready=None):
    return Task(name, (steps,), partial(_cases, ready=ready))


SCHEMA = Schema(
    "miniature_photo_scale_reference_plane",
    (
        Tool(
            "plane",
            ("read_reference_plane", "survey_ruler_alignment"),
            (
                "Read the ruler/target coplanarity survey.",
                "Inspect the target dimension and surveyed plane relation.",
            ),
            (PHOTO,),
        ),
        Tool(
            "scale",
            ("read_ruler_calibration", "lookup_scale_segment"),
            (
                "Read calibration for the traced ruler span.",
                "Look up its physical length and certification.",
            ),
            (PHOTO,),
        ),
        Tool(
            "spans",
            ("read_pixel_spans", "get_measured_pixels"),
            (
                "Read measured pixel spans and any independent projection check.",
                "Inspect the ruler and target spans, their image basis and independent scale-validity evidence.",
            ),
            (PHOTO,),
        ),
        Tool(
            "annotate",
            ("write_planar_estimate", "annotate_projected_size"),
            (
                "Save a qualified planar estimate to 0.1 mm (half up).",
                "Log a planar dimension in mm, one decimal, rounding halves up.",
            ),
            (
                PHOTO,
                Parameter(("dimension", "target_dimension")),
                Parameter(("estimate_mm", "length_mm")),
            ),
        ),
        Tool(
            "export",
            ("read_size_export", "inspect_annotation_copy"),
            (
                "Read the independent annotation export.",
                "Check what the viewer actually displays for an export reference.",
            ),
            (Parameter(("export", "viewer_ref")),),
        ),
    ),
    (
        _task(
            "plane_survey",
            (
                User(
                    (
                        "Is the ruler coplanar with its target in {photo}? Just read the survey.",
                        "What plane relation was recorded for {photo}?",
                        "Pull the ruler alignment evidence for {photo}, not a size estimate.",
                    )
                ),
                PLANE,
                Assistant(
                    ("{dimension}: {relation} (survey tolerance {tolerance} mm).",)
                ),
            ),
        ),
        _task(
            "ruler_calibration",
            (
                User(
                    (
                        "Read the ruler span calibration on {photo}.",
                        "What physical span and certification are documented for {photo}'s ruler?",
                        "Check the ruler calibration record for {photo} only.",
                    )
                ),
                SCALE,
                Assistant(("Ruler span: {length} mm ({calibration}).",)),
            ),
        ),
        _task(
            "measured_pixels",
            (
                User(
                    (
                        "Give me the ruler and target pixel spans from {photo}.",
                        "What pixel lengths were recorded for {photo}? Don't convert them.",
                        "Read the recorded ruler and target pixel spans in {photo}, without converting them.",
                    )
                ),
                SPANS,
                Assistant(("Ruler: {ruler} px; target: {target} ({pixel_basis}).",)),
            ),
        ),
        _task(
            "estimate_preview",
            (
                User(
                    (
                        "What dimension can we estimate from {photo}? Leave it unannotated.",
                        "Review the scale evidence and give a read-only estimate for {photo} if justified.",
                        "Can {photo} support a planar size estimate? Don't write an annotation.",
                    )
                ),
                PLANE,
                SCALE,
                SPANS,
                Assistant(("{note}",)),
            ),
        ),
        _task(
            "conditional_annotation_a",
            (
                APPLY,
                PLANE,
                SCALE,
                SPANS,
                Call(
                    "annotate",
                    photo="{photo}",
                    dimension="{survey.dimension}",
                    estimate_mm="{estimate}",
                    save_as="write",
                ),
                Call("export", export="{write.export}"),
                Assistant(("{note} Receipt {write.receipt}. {check}",)),
            ),
            True,
        ),
        _task(
            "conditional_annotation_b",
            (
                APPLY,
                PLANE,
                SCALE,
                SPANS,
                Assistant(("{note} I didn't annotate the photo.",)),
            ),
            False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "plane": (direct_case, _plane),
    "scale": (direct_case, _scale),
    "spans": (direct_case, _spans),
    "annotate": (direct_case, _annotate),
    "export": (direct_case, _read_export),
}
