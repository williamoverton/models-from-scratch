"""Resolve a revision note from its explicit anchor, not its old screen position."""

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


_active = ContextVar("revision_anchor_case")


def _prepare(*keys):
    def prepare(*, task_id, case):
        _active.set(case)
        return Decision(case, {key: case[key] for key in keys})

    return prepare


def _instruction(note):
    case = _active.get()
    return case["instruction"] if note == case["note"] else "No record for this note."


def _location(shot, anchor_kind, anchor_value):
    case = _active.get()
    if (shot, anchor_kind, anchor_value) != (
        case["shot"],
        case["anchor_kind"],
        case["anchor_value"],
    ):
        return "No record for this timeline query."
    frames = case["matches"]
    result = {"revision": case["revision"], "timing": case["history"]["mode"]}
    if len(frames) == 1:
        return {**result, "frame": frames[0]}
    return {**result, "matches": frames}


def _history(shot):
    case = _active.get()
    return case["history"] if shot == case["shot"] else "No record for this shot."


def _saved(note):
    case = _active.get()
    return case["saved"] if note == case["note"] else "No record for this note."


def _attach(note, revision, frame):
    case = _active.get()
    if (note, revision, [int(frame)]) != (
        case["note"],
        case["revision"],
        case["matches"],
    ):
        return "Placement refused."
    return {"attached_at": int(frame)}


def _cases(branch):
    def cases(rng, count):
        for ref in rng.sample(range(2**24), count):
            shot, revision, drawing = (f"{n:05x}" for n in rng.sample(range(2**20), 3))
            old = rng.randint(6, 170)
            cut = old - rng.randint(1, 5)
            added = rng.randint(1, 8)
            ripple = rng.choice((False, True))
            new = old + added if ripple else old
            if branch in ("drawing", "missing_drawing", "ambiguous_drawing"):
                kind = "drawing"
            elif branch in ("absolute", "outside"):
                kind = "absolute frame"
            else:
                kind = rng.choice(("drawing", "absolute frame"))
            value = drawing if kind == "drawing" else str(old)
            matches = [new if kind == "drawing" else old]
            if branch in ("missing_drawing", "outside"):
                matches = []
            elif branch == "ambiguous_drawing":
                matches.append(new + rng.randint(2, 12))
            stored = (matches or [old])[0]
            if branch == "stale":
                stored = old if stored != old else old + rng.randint(1, 8)
            history = {
                "mode": "ripple insert" if ripple else "preserve frame numbers",
                "start": cut,
                "length": added,
            }
            yield {
                "note": f"{ref:06x}",
                "shot": shot,
                "revision": revision,
                "anchor_kind": kind,
                "anchor_value": value,
                "matches": matches,
                "history": history,
                "instruction": {"shot": shot, "kind": kind, "target": value},
                "saved": {"frame": stored},
            }

    return cases


_PLACE = User(
    (
        "Place revision note {note} on the current timeline using its explicit anchor. Follow a drawing only if it has one match; keep an absolute frame number fixed if it still exists. Don't guess or place an unresolved note.",
        "Update the placement for note {note} after the timing edit. Use its named drawing's only frame or its fixed frame number, whichever the instruction says. Leave it alone if there is no single valid location.",
        "Use the recorded anchor for {note}, not its old location. Attach to the unique current drawing match or the explicitly numbered frame if present. Make no change for a missing or ambiguous anchor.",
    )
)
_AUDIT = User(
    (
        "Audit saved placement for note {note} against its explicit anchor on the current timeline. No edits.",
        "Does note {note} still sit at the single frame its anchor resolves to? Inspect only.",
        "Check the saved frame of {note} against the current resolution of its recorded anchor. Don't move it.",
    )
)
_HISTORY = User(
    (
        "For shot {shot}, read the last timing edit: did it ripple or preserve numbering, and where and by how much?",
        "What timing operation was recorded last on {shot}? Give its mode, start and length.",
        "Look up the insertion or preserve operation in the timing history for {shot}.",
    )
)
_LOOKUP = User(
    (
        "On shot {shot}, look up the current frames for {anchor_kind} {anchor_value}. Don't attach anything.",
        "Where does {anchor_kind} {anchor_value} resolve on the latest sheet for {shot}?",
        "Read the current timeline of {shot} for this anchor only: {anchor_kind} {anchor_value}.",
    )
)
_INSTRUCTION = Call("instruction", save_as="intent")
_LOCATION = Call(
    "location",
    save_as="live",
    shot="{intent.shot}",
    anchor_kind="{intent.kind}",
    anchor_value="{intent.target}",
)
_ATTACH = Call(
    "attach",
    save_as="receipt",
    note="{note}",
    revision="{live.revision}",
    frame="{live.frame}",
)
_PLACE_CALLS = (_INSTRUCTION, _LOCATION)
_AUDIT_CALLS = (
    Call("saved", save_as="saved_link"),
    Call("instruction", save_as="intent", note="{note}"),
    _LOCATION,
)


def _task(branch, prompt, calls, answer):
    return Task(branch, ((prompt, *calls, Assistant((answer,))),), _cases(branch))


_NOTE = Parameter(("note", "note_ref"))
_SHOT = Parameter(("shot", "shot_ref"))
SCHEMA = Schema(
    id="animation_shot_revision_note_frame_anchor",
    offer_all_tools=True,
    tools=(
        Tool(
            "instruction",
            ("read_note_anchor", "get_revision_instruction"),
            (
                "Read the note's explicit drawing or frame anchor.",
                "Look up the anchor declared on the note.",
            ),
            (_NOTE,),
        ),
        Tool(
            "location",
            ("lookup_current_anchor", "find_timeline_matches"),
            (
                "Find frames matching an anchor on the current sheet.",
                "Read the latest revision's anchor matches.",
            ),
            (
                _SHOT,
                Parameter(("anchor_kind", "anchor_type")),
                Parameter(("anchor_value", "anchor_key")),
            ),
        ),
        Tool(
            "history",
            ("read_timing_history", "get_last_timeline_edit"),
            (
                "Read the last timing operation and frame span.",
                "Inspect whether the recorded edit rippled or preserved numbering.",
            ),
            (_SHOT,),
        ),
        Tool(
            "saved",
            ("read_saved_note_frame", "get_note_placement"),
            (
                "Read the note's stored frame from the review board.",
                "Look up the persisted note position.",
            ),
            (_NOTE,),
        ),
        Tool(
            "attach",
            ("attach_note_to_frame", "set_revision_note_position"),
            (
                "Place the note at a resolved frame on a specified revision.",
                "Save the note location against the inspected timeline.",
            ),
            (
                _NOTE,
                Parameter(("revision", "timeline_version")),
                Parameter(("frame", "destination")),
            ),
        ),
    ),
    tasks=(
        _task(
            "drawing",
            _PLACE,
            (*_PLACE_CALLS, _ATTACH),
            "Attached {note} at frame {receipt.attached_at}, the current match for drawing {intent.target}.",
        ),
        _task(
            "absolute",
            _PLACE,
            (*_PLACE_CALLS, _ATTACH),
            "Attached {note} at its specified absolute frame {receipt.attached_at}; no drawing offset was applied.",
        ),
        _task(
            "missing_drawing",
            _PLACE,
            _PLACE_CALLS,
            "Drawing {intent.target} has no match on the current sheet. I left the note alone.",
        ),
        _task(
            "ambiguous_drawing",
            _PLACE,
            _PLACE_CALLS,
            "Drawing {intent.target} has multiple matches ({live.matches}); I did not choose between them.",
        ),
        _task(
            "outside",
            _PLACE,
            _PLACE_CALLS,
            "Absolute frame {intent.target} isn't present on the current sheet. Nothing was attached.",
        ),
        _task(
            "confirmed",
            _AUDIT,
            _AUDIT_CALLS,
            "The stored frame {saved_link.frame} agrees with the current {intent.kind} anchor. No change made.",
        ),
        _task(
            "stale",
            _AUDIT,
            _AUDIT_CALLS,
            "The saved note is at frame {saved_link.frame}, but its {intent.kind} anchor resolves to {live.frame}. I did not move it.",
        ),
        _task(
            "history",
            _HISTORY,
            (Call("history", save_as="timing"),),
            "The last edit used {timing.mode}, starting at frame {timing.start} for {timing.length} frames.",
        ),
        _task(
            "lookup",
            _LOOKUP,
            (Call("location", save_as="live"),),
            "The current sheet resolves that anchor to frame {live.frame}. No note was changed.",
        ),
    ),
)

SIMULATIONS = {
    "instruction": (_prepare("note"), _instruction),
    "location": (_prepare("shot", "anchor_kind", "anchor_value"), _location),
    "history": (_prepare("shot"), _history),
    "saved": (_prepare("note"), _saved),
    "attach": (_prepare("note", "revision", "frame"), _attach),
}
