"""Resolve the visible swatch face and the edge at the mount hinge separately."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Swatch:
    mount: str
    face: str
    edge: str
    receipt: str
    locked: bool
    observed_face: str
    observed_edge: str


def _records():
    rng = Random(617430)
    routes = [
        route
        for route in ("saved", "locked", "no_face", "no_edge", "agree", "disagree")
        for _ in range(240)
    ]
    rng.shuffle(routes)
    ids = iter(rng.sample(range(0x10000, 0x100000), 3 * len(routes)))
    faces = ("felt", "wire", "coated", "uncoated")
    edges = ("north", "east", "south", "west")
    for route in routes:
        swatch, mount, receipt = (f"{next(ids):05X}" for _ in range(3))
        face = rng.choice(faces)
        edge = rng.choice(edges)
        observed_face, observed_edge = face, edge
        if route == "disagree":
            if rng.choice((True, False)):
                observed_face = rng.choice(
                    tuple(value for value in faces if value != face)
                )
            else:
                observed_edge = rng.choice(
                    tuple(value for value in edges if value != edge)
                )
        yield (
            swatch,
            Swatch(
                mount,
                "unresolved" if route == "no_face" else face,
                "unresolved" if route == "no_edge" else edge,
                receipt,
                route == "locked",
                observed_face,
                observed_edge,
            ),
        )


_SWATCHES = dict(_records())
_MOUNTS = {record.mount: record for record in _SWATCHES.values()}
_RECEIPTS = {record.receipt: (swatch, record) for swatch, record in _SWATCHES.items()}


def _label(swatch):
    record = _SWATCHES[swatch]
    return {"face_out": record.face, "mount": record.mount}


def _hinge(mount):
    return {"edge_at_hinge": _MOUNTS[mount].edge}


def _photo(swatch):
    record = _SWATCHES[swatch]
    return {"face_out": record.observed_face, "edge_at_hinge": record.observed_edge}


def _preview(swatch, face, edge):
    record = _SWATCHES[swatch]
    if "unresolved" in (record.face, record.edge) or (face, edge) != (
        record.face,
        record.edge,
    ):
        return {"status": "orientation unsupported"}
    if record.locked:
        return {"status": "mount record locked"}
    return {"status": "ready", "receipt": record.receipt}


def _save(receipt):
    swatch, record = _RECEIPTS[receipt]
    if record.locked or "unresolved" in (record.face, record.edge):
        return {"status": "refused"}
    return {"status": "saved", "swatch": swatch}


def _cases(rng, count, *, route=None):
    eligible = []
    for swatch, record in _SWATCHES.items():
        resolved = "unresolved" not in (record.face, record.edge)
        match = (record.face, record.edge) == (
            record.observed_face,
            record.observed_edge,
        )
        if not (
            route is None
            or route == "no_face"
            and record.face == "unresolved"
            or route == "no_edge"
            and record.edge == "unresolved"
            or route == "locked"
            and record.locked
            or route == "saved"
            and resolved
            and not record.locked
            or route == "agree"
            and resolved
            and match
            or route == "disagree"
            and resolved
            and not match
            or route == "inconclusive"
            and not resolved
        ):
            continue
        case = {"swatch": swatch, "mount": record.mount}
        if not resolved:
            if record.face == "unresolved":
                case.update(
                    known="hinge edge", known_value=record.edge, missing="outward face"
                )
            else:
                case.update(
                    known="outward face", known_value=record.face, missing="hinge edge"
                )
        eligible.append(case)
    return rng.sample(eligible, count)


_SWATCH = Parameter(("swatch", "sample_ref"))
_MOUNT = Parameter(("mount", "card_mount"))
_LABEL = Call("label", swatch="{swatch}", save_as="label")
_HINGE = Call("hinge", mount="{label.mount}", save_as="hinge")
_PHOTO = Call("photo", swatch="{swatch}", save_as="photo")
_UPDATE = User(
    (
        "For swatch {swatch}, save which face is out and which sheet edge is at the hinge, but only if both records are clear and the preview is ready.",
        "Record the mounted orientation of {swatch} if the label and hinge note both identify it and the preview allows it. Don't guess.",
        "Check the face label and the mount reference for {swatch}. Apply the orientation only if both are resolved and it passes preview.",
    )
)
_AUDIT = User(
    (
        "Compare the inspection photo for {swatch} with both the face label and the hinge note. Do they agree? Don't edit it.",
        "Audit swatch {swatch}: does the physical inspection show the same face and hinge edge as the two records?",
        "For {swatch}, cross-check what the photo shows against the label and mount note. Report, don't fix.",
    )
)


def _update(route):
    if route == "no_face":
        return (
            _UPDATE,
            _LABEL,
            Assistant(
                (
                    "The outward face is unresolved on the label. I didn't save an orientation.",
                )
            ),
        )
    if route == "no_edge":
        return (
            _UPDATE,
            _LABEL,
            _HINGE,
            Assistant(
                (
                    "The label identifies the {label.face_out} face, but the hinge edge is unresolved. Nothing was saved.",
                )
            ),
        )
    steps = (
        _UPDATE,
        _LABEL,
        _HINGE,
        Call(
            "preview",
            swatch="{swatch}",
            face="{label.face_out}",
            edge="{hinge.edge_at_hinge}",
            save_as="preview",
        ),
    )
    if route == "locked":
        return (
            *steps,
            Assistant(
                ("Preview reports a locked mount record. No orientation was saved.",)
            ),
        )
    return (
        *steps,
        Call("save", receipt="{preview.receipt}"),
        Assistant(
            (
                "Saved for {result.swatch}: {label.face_out} face out, {hinge.edge_at_hinge} sheet edge at the hinge.",
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("label", _label),
        ("hinge", _hinge),
        ("photo", _photo),
        ("preview", _preview),
        ("save", _save),
    )
}

SCHEMA = Schema(
    id="paper_sample_swatch_face_orientation",
    offer_all_tools=True,
    tools=(
        Tool(
            "label",
            ("read_swatch_label", "swatch_face_tag"),
            (
                "Read the outward face and mount reference.",
                "Look up a swatch's tagged face and mount.",
            ),
            (_SWATCH,),
        ),
        Tool(
            "hinge",
            ("read_mount_note", "mount_reference_edge"),
            (
                "Find the original sheet edge at a mount's hinge.",
                "Get the mounting reference edge from a card note.",
            ),
            (_MOUNT,),
        ),
        Tool(
            "photo",
            ("read_photo_inspection", "physical_orientation_log"),
            (
                "Read what face and hinge edge the inspector saw in the photo.",
                "Get independent photo observations of a mounted swatch.",
            ),
            (_SWATCH,),
        ),
        Tool(
            "preview",
            ("preview_orientation", "check_mount_entry"),
            (
                "Check a proposed face and hinge edge without saving.",
                "Validate a swatch orientation proposal and return a receipt if eligible.",
            ),
            (
                _SWATCH,
                Parameter(("face", "face_out")),
                Parameter(("edge", "hinge_edge")),
            ),
        ),
        Tool(
            "save",
            ("save_mount_orientation", "apply_orientation_preview"),
            (
                "Save the orientation from an eligible preview receipt.",
                "Commit a validated mount entry using its receipt.",
            ),
            (Parameter(("receipt", "preview_ref")),),
        ),
    ),
    tasks=(
        *(
            Task(route, (_update(route),), partial(_cases, route=route))
            for route in ("saved", "locked", "no_face", "no_edge")
        ),
        *(
            Task(
                route,
                ((_AUDIT, _PHOTO, _LABEL, _HINGE, Assistant((reply,))),),
                partial(_cases, route=route),
            )
            for route, reply in (
                (
                    "agree",
                    "They agree: {photo.face_out} face out and {photo.edge_at_hinge} edge at the hinge.",
                ),
                (
                    "disagree",
                    "They disagree. Photo: {photo.face_out} face, {photo.edge_at_hinge} edge. Records: {label.face_out} face, {hinge.edge_at_hinge} edge.",
                ),
                (
                    "inconclusive",
                    "The photo and records agree on the {known} ({known_value}). The records don't resolve the {missing}, so I can't verify the full orientation.",
                ),
            )
        ),
        Task(
            "read_label",
            (
                (
                    User(
                        (
                            "Read only the face label on swatch {swatch}.",
                            "What does the tag on {swatch} say about the outward face?",
                            "Pull the face label and mount reference for {swatch}, not the inspection photo.",
                        )
                    ),
                    _LABEL,
                    Assistant(
                        (
                            "Outward face on the label: {label.face_out}. Mount: {label.mount}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_hinge",
            (
                (
                    User(
                        (
                            "Which original sheet edge is at the hinge on mount {mount}?",
                            "Pull the mounting edge note for {mount}.",
                            "What does the mount note for {mount} say about the hinge reference edge?",
                        )
                    ),
                    Call("hinge", mount="{mount}"),
                    Assistant(("Recorded edge at the hinge: {result.edge_at_hinge}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_photo",
            (
                (
                    User(
                        (
                            "Read only the physical photo inspection for swatch {swatch}.",
                            "What face and hinge edge did the inspector see on {swatch}?",
                            "Find the photo observations of {swatch}; don't compare to the labels.",
                        )
                    ),
                    _PHOTO,
                    Assistant(
                        (
                            "Photo inspection: {photo.face_out} face out, {photo.edge_at_hinge} edge at the hinge.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
