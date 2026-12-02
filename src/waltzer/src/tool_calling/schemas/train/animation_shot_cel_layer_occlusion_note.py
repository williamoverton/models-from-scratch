"""Document intended occlusion without mistaking an empty layer for a hidden cel."""

from contextvars import ContextVar

from ...schema_types import (
    Assistant,
    Call,
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
)


_active = ContextVar("occlusion_case")


def _prepare(*, task_id, case):
    _active.set(case)
    return Decision(case, {key: case[key] for key in ("shot", "frame")})


def _at(shot, frame):
    case = _active.get()
    return case if (shot, frame) == (case["shot"], case["frame"]) else None


def _read(field):
    def resolve(shot, frame):
        case = _at(shot, frame)
        return case[field] if case is not None else "No record for this shot and frame."

    return resolve


_layer = _read("layout")
_view = _read("composite")
_proof = _read("proof")
_note = _read("entry")


def _record(shot, frame, cel, front):
    case = _at(shot, frame)
    if case is None:
        return "No record for this shot and frame."
    layer, view = case["layout"], case["composite"]
    if (
        cel != layer["expected"]
        or cel != layer["loaded"]
        or front != layer["front"]
        or front != view["front"]
        or view["visibility"] != "hidden"
    ):
        return "Note refused."
    return {"saved": "intended occlusion"}


def _cases(branch):
    def cases(rng, count):
        for ref in rng.sample(range(2**24), count):
            cel, alternate, front, other_front = (
                f"{n:05x}" for n in rng.sample(range(2**20), 4)
            )
            layout = {"expected": cel, "loaded": cel, "front": front}
            composite = {"visibility": "hidden", "front": front}
            entry = {"cel": cel, "front": front}
            if branch == "load_gap":
                layout["loaded"] = rng.choice(("empty", alternate))
            elif branch == "visible":
                composite["visibility"] = rng.choice(("visible", "partially visible"))
            elif branch == "wrong_cover":
                composite["front"] = rng.choice((other_front, "none"))
            elif branch == "note_drift":
                mismatch = rng.choice(("cel", "front"))
                entry[mismatch] = alternate if mismatch == "cel" else other_front
            elif branch == "composite_drift":
                if rng.choice((False, True)):
                    composite["visibility"] = rng.choice(
                        ("visible", "partially visible")
                    )
                else:
                    composite["front"] = rng.choice((other_front, "none"))
            elif branch == "view":
                composite["visibility"] = rng.choice(
                    ("visible", "partially visible", "hidden")
                )
                composite["front"] = rng.choice((front, other_front))
            elif branch == "layout":
                layout["loaded"] = rng.choice((cel, "empty", alternate))
            proof = {
                "plate": f"{rng.getrandbits(24):06x}",
                "pass": rng.choice(("contact", "lighting", "final comp")),
            }
            yield {
                "shot": f"{ref:06x}",
                "frame": str(rng.randint(1, 220)),
                "layout": layout,
                "composite": composite,
                "entry": entry,
                "proof": proof,
            }

    return cases


_NOTE = User(
    (
        "On {shot} at frame {frame}, log intended occlusion only if the expected cel is loaded and the composite shows it fully hidden behind the planned foreground cel.",
        "Check {shot}, frame {frame}. Add an occlusion note only when the assigned drawing is actually loaded and the preview confirms it is completely hidden by the planned cover.",
        "For frame {frame} of {shot}, note deliberate hiding only if the right cel exists on the layer and the planned foreground really obscures all of it. Otherwise leave it alone.",
    )
)
_AUDIT = User(
    (
        "Verify the saved occlusion note at {shot} frame {frame} against both the layer record and the composite. Don't edit it.",
        "Does the existing occlusion note for frame {frame} of {shot} match the layers and what the preview shows?",
        "Audit the recorded occlusion on {shot}, frame {frame}, using layout and playback evidence. No changes.",
    )
)
_READ_LAYER = User(
    (
        "Check the loaded and expected drawings in the layer record for {shot}, frame {frame}.",
        "What does the layer plan list at frame {frame} of {shot}, and what is actually loaded?",
        "Read the layer assignment for {shot} at frame {frame}, not the rendered view.",
    )
)
_READ_VIEW = User(
    (
        "Look at composite visibility for {shot} at frame {frame}.",
        "How much of the subject is visible in the preview of {shot} frame {frame}, and what's in front?",
        "Read the rendered visibility and foreground at frame {frame} of {shot}.",
    )
)
_AT = {"shot": "{shot}", "frame": "{frame}"}
_LAYER = Call("layer", save_as="layers")
_VIEW = Call("view", save_as="view", **_AT)
_LOG = Call(
    "record", save_as="receipt", **_AT, cel="{layers.loaded}", front="{view.front}"
)
_AUDIT_CALLS = (
    Call("note", save_as="note"),
    Call("layer", save_as="layers", **_AT),
    _VIEW,
)


def _task(branch, prompt, calls, answer):
    return Task(branch, ((prompt, *calls, Assistant((answer,))),), _cases(branch))


_SCOPE = (Parameter(("shot", "shot_ref")), Parameter(("frame", "frame_number")))
SCHEMA = Schema(
    id="animation_shot_cel_layer_occlusion_note",
    offer_all_tools=True,
    tools=(
        Tool(
            "layer",
            ("read_cel_layers", "get_layer_assignment"),
            (
                "Read planned and loaded drawings plus planned cover.",
                "Look up the layer record for one frame.",
            ),
            _SCOPE,
        ),
        Tool(
            "view",
            ("read_composite_visibility", "get_render_coverage"),
            (
                "Read rendered visibility and foreground drawing.",
                "Inspect the playback visibility observation.",
            ),
            _SCOPE,
        ),
        Tool(
            "note",
            ("read_occlusion_note", "get_saved_cover_note"),
            (
                "Get the recorded cel and cover for an occlusion note.",
                "Read the existing frame annotation.",
            ),
            _SCOPE,
        ),
        Tool(
            "record",
            ("record_occlusion_note", "annotate_intended_cover"),
            (
                "Save a confirmed intentional occlusion.",
                "Record which loaded cel the foreground hides.",
            ),
            (
                *_SCOPE,
                Parameter(("cel", "hidden_drawing")),
                Parameter(("front", "cover_drawing")),
            ),
        ),
        Tool(
            "proof",
            ("read_preview_source", "get_composite_provenance"),
            (
                "Identify the plate and pass used for the frame preview.",
                "Find the source behind the composite observation.",
            ),
            _SCOPE,
        ),
    ),
    tasks=(
        _task(
            "record",
            _NOTE,
            (_LAYER, _VIEW, _LOG),
            "Recorded intended occlusion: {layers.loaded} is loaded and fully hidden by {view.front}.",
        ),
        _task(
            "load_gap",
            _NOTE,
            (_LAYER, _VIEW),
            "No note added. The layer expects {layers.expected} but shows {layers.loaded}; absence from the composite does not prove occlusion.",
        ),
        _task(
            "visible",
            _NOTE,
            (_LAYER, _VIEW),
            "No note added: the loaded drawing is {view.visibility}, not fully hidden.",
        ),
        _task(
            "wrong_cover",
            _NOTE,
            (_LAYER, _VIEW),
            "No note added. The planned cover is {layers.front}, but playback reports {view.front}.",
        ),
        _task(
            "layout",
            _READ_LAYER,
            (_LAYER,),
            "Expected {layers.expected}; loaded: {layers.loaded}; planned cover: {layers.front}.",
        ),
        _task(
            "view",
            _READ_VIEW,
            (Call("view", save_as="view"),),
            "The composite reports {view.visibility}; foreground: {view.front}.",
        ),
        _task(
            "proof",
            User(
                (
                    "Which plate and pass sourced the composite for {shot} at {frame}?",
                    "Look up the preview source for frame {frame} of {shot}.",
                    "Give me the render plate and pass behind the {shot} frame {frame} preview.",
                )
            ),
            (Call("proof", save_as="source"),),
            "The composite comes from plate {source.plate}, pass {source.pass}.",
        ),
        _task(
            "note_confirmed",
            _AUDIT,
            _AUDIT_CALLS,
            "The note agrees with both records: loaded cel {note.cel} is hidden by {note.front}.",
        ),
        _task(
            "note_drift",
            _AUDIT,
            _AUDIT_CALLS,
            "The note names cel {note.cel} and cover {note.front}, but the loaded cel is {layers.loaded} and playback shows cover {view.front}. Nothing changed.",
        ),
        _task(
            "composite_drift",
            _AUDIT,
            _AUDIT_CALLS,
            "The note and layer agree on {note.cel} and planned cover {note.front}, but the composite reports {view.visibility} with foreground {view.front}. It doesn't confirm the note; nothing changed.",
        ),
    ),
)

SIMULATIONS = {
    "layer": (_prepare, _layer),
    "view": (_prepare, _view),
    "note": (_prepare, _note),
    "record": (_prepare, _record),
    "proof": (_prepare, _proof),
}
