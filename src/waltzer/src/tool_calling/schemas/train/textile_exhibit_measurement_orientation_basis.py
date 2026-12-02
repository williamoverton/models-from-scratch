"""Order label dimensions from mounting records, not the photographed orientation."""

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


_AXES = ("warp", "weft")


def _dimensions(lengths, vertical):
    index = _AXES.index(vertical)
    return f"{lengths[index]} × {lengths[1 - index]} cm (H × W)"


def _fixtures():
    rng = Random(83177)
    refs = iter(rng.sample(range(0x10000, 0x100000), 224 * 3 * 2 * 7))
    surveys, photos, plans, notes, receipts, cases = {}, {}, {}, {}, {}, []
    for plan_status in ("approved", "unapproved", "different_mount"):
        for agrees in (False, True):
            for _ in range(224):
                obj, mount, other_mount, other_obj, note, receipt, photo = (
                    f"{next(refs):05X}" for _ in range(7)
                )
                lengths = tuple(rng.sample(range(34, 185), 2))
                surveys[obj] = lengths
                width, height = rng.sample(range(620, 1800), 2)
                photo_axis = rng.choice(_AXES)
                photos[obj] = photo, width, height, photo_axis
                vertical = rng.choice(_AXES)
                planned_mount = (
                    other_mount if plan_status == "different_mount" else mount
                )
                plans[obj, mount] = (
                    planned_mount,
                    vertical,
                    plan_status != "unapproved",
                    note,
                )
                discrepancy = (
                    rng.choice(("axis", "object", "mount")) if not agrees else None
                )
                notes[note] = (
                    other_obj if discrepancy == "object" else obj,
                    other_mount if discrepancy == "mount" else mount,
                    next(a for a in _AXES if a != vertical)
                    if discrepancy == "axis"
                    else vertical,
                )
                receipts[obj, mount] = receipt
                fields = dict(
                    object_ref=obj,
                    mount=mount,
                    photo_width=width,
                    photo_axis=photo_axis,
                )
                cases.append((fields, plan_status == "approved", agrees))
    return surveys, photos, plans, notes, receipts, cases


_SURVEYS, _PHOTOS, _PLANS, _NOTES, _RECEIPTS, _CASES = _fixtures()


def _photo(object_ref):
    image, width, height, vertical = _PHOTOS[object_ref]
    return {
        "image": image,
        "pixels": f"{width} × {height} (W × H)",
        "vertical": vertical,
    }


def _survey(object_ref):
    warp, weft = _SURVEYS[object_ref]
    return {"warp_cm": warp, "weft_cm": weft}


def _preview(object_ref, mount):
    plan = _PLANS.get((object_ref, mount))
    if plan is None:
        return {
            "approved": False,
            "status": "no plan indexed for this object and mount",
        }
    planned_mount, vertical, approved, note = plan
    if planned_mount != mount or not approved:
        return {"approved": approved, "plan_mount": planned_mount}
    return {
        "vertical": vertical,
        "line": _dimensions(_SURVEYS[object_ref], vertical),
        "note": note,
    }


def _hanging_note(note):
    obj, mount, vertical = _NOTES[note]
    return {"object": obj, "mount": mount, "vertical": vertical}


def _stage(object_ref, mount, note):
    plan = _PLANS.get((object_ref, mount))
    if plan is None:
        return {"status": "refused"}
    planned_mount, vertical, approved, linked = plan
    if (
        not approved
        or planned_mount != mount
        or note != linked
        or _NOTES[note] != (object_ref, mount, vertical)
    ):
        return {"status": "refused"}
    return {"receipt": _RECEIPTS[object_ref, mount]}


def _cases(rng, count, *, eligible=None, agrees=None):
    return rng.sample(
        [
            fields
            for fields, can_preview, installs_as_planned in _CASES
            if (eligible is None or can_preview == eligible)
            and (agrees is None or installs_as_planned == agrees)
        ],
        count,
    )


def _task(task_id, request, reply, *calls, **criteria):
    return Task(
        task_id, ((request, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_OBJECT = Parameter(("object_ref", "accession"))
_MOUNT = Parameter(("mount", "mount_ref"))
_NOTE = Parameter(("note", "hanger_log"))
_PREVIEW = Call("preview", save_as="plan", object_ref="{object_ref}", mount="{mount}")
_INSTALLED = Call("note", save_as="hung", note="{plan.note}")
_LOOK = User(
    (
        "The photo of {object_ref} is {photo_width} px wide. Preview H × W for mount {mount} from its approved hanging plan instead.",
        "The photo shows {photo_axis} vertical on {object_ref}. What dimensions does the approved plan for {mount} imply? Preview only.",
        "For {object_ref}, preview height then width for {mount} from its approved plan, not the pictured {photo_axis}-vertical setup. No edits.",
    )
)
_APPLY = User(
    (
        "The photo of {object_ref} is {photo_width} px wide. Stage H × W on {mount} only if the approved plan and hanging note agree for that object and mount.",
        "The reference shot shows {photo_axis} vertical on {object_ref}. Draft H × W for {mount} only if the hanger's note confirms the approved plan for that setup.",
        "Ignore the photo's {photo_width} px width. For {object_ref} on {mount}, draft H × W only if the approved plan and hanging note confirm the same setup and axis.",
    )
)

SCHEMA = Schema(
    "textile_exhibit_measurement_orientation_basis",
    (
        Tool(
            "photo",
            ("read_photo_geometry", "get_photo_frame"),
            (
                "Read image pixel dimensions and photographed vertical axis.",
                "Inspect framing in the reference image, not the mount.",
            ),
            (_OBJECT,),
        ),
        Tool(
            "survey",
            ("read_textile_axis_survey", "get_flat_measurements"),
            (
                "Read flat warp and weft lengths in cm.",
                "Get physical survey lengths without any hanging order.",
            ),
            (_OBJECT,),
        ),
        Tool(
            "preview",
            ("preview_hanging_dimensions", "plan_dimension_line"),
            (
                "Order the survey from the approved mount plan, returning a hanging note ref.",
                "Preview H × W from an approved plan for this mount; no edit.",
            ),
            (_OBJECT, _MOUNT),
        ),
        Tool(
            "note",
            ("read_hanging_note", "inspect_installed_axis"),
            (
                "Read the actual object, mount and vertical axis logged by the hanger.",
                "Open the independent installation observation.",
            ),
            (_NOTE,),
        ),
        Tool(
            "stage",
            ("stage_hanging_dimensions", "save_mount_dimension_line"),
            (
                "Stage authorized H × W using a corroborated hanging note.",
                "Draft approved dimensions only for the confirmed mount.",
            ),
            (_OBJECT, _MOUNT, _NOTE),
        ),
    ),
    (
        _task(
            "reference_photo",
            User(
                (
                    "What are the reference photo's pixel dimensions and pictured vertical axis for {object_ref}?",
                    "Read frame geometry for the photo of {object_ref}, not the exhibit dimensions.",
                    "For {object_ref}, give me the reference image size in pixels and which axis it shows vertical.",
                )
            ),
            "Photo {result.image}: {result.pixels}; {result.vertical} is pictured vertical.",
            Call("photo", object_ref="{object_ref}"),
        ),
        _task(
            "survey_axes",
            User(
                (
                    "What lengths did the survey record along warp and weft for {object_ref}?",
                    "Give me the raw physical axis measurements for {object_ref}. Don't reorder them for hanging.",
                    "Read the flat measurement survey for {object_ref}, in centimetres.",
                )
            ),
            "Survey: warp {result.warp_cm} cm; weft {result.weft_cm} cm.",
            Call("survey", object_ref="{object_ref}"),
        ),
        _task(
            "preview_approved",
            _LOOK,
            "{plan.line}; the approved plan hangs {plan.vertical} vertically. Nothing staged.",
            _PREVIEW,
            eligible=True,
        ),
        _task(
            "preview_no_plan",
            _LOOK,
            "No approved plan for {mount}: the retrieved plan is for {plan.plan_mount} (approved: {plan.approved}). Nothing staged.",
            _PREVIEW,
            eligible=False,
        ),
        _task(
            "stage_confirmed",
            _APPLY,
            "Staged {plan.line} for {hung.mount} after confirming {hung.vertical} vertical. Receipt: {result.receipt}.",
            _PREVIEW,
            _INSTALLED,
            Call(
                "stage", object_ref="{object_ref}", mount="{mount}", note="{plan.note}"
            ),
            eligible=True,
            agrees=True,
        ),
        _task(
            "stage_no_plan",
            _APPLY,
            "No approved plan for {mount}: found {plan.plan_mount} (approved: {plan.approved}). I left the draft unchanged.",
            _PREVIEW,
            eligible=False,
        ),
        _task(
            "stage_note_conflict",
            _APPLY,
            "The plan calls for {plan.vertical} vertical on {object_ref}/{mount}; the hanger logged {hung.vertical} on {hung.object}/{hung.mount}. Nothing staged.",
            _PREVIEW,
            _INSTALLED,
            eligible=True,
            agrees=False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("photo", _photo),
        ("survey", _survey),
        ("preview", _preview),
        ("note", _hanging_note),
        ("stage", _stage),
    )
}
