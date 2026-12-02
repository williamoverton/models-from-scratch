"""Keep segment easing separate from keyframe timing in a local timeline."""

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

_KEYS = ("A", "B", "C", "D")
_SEGMENTS = ("A-B", "B-C", "C-D")
_CURVES = ("hold", "linear", "ease-in-out")


def _frames(clip):
    rng = Random(f"timeline:{clip}")
    a = rng.randrange(8)
    b = a + rng.randrange(9, 22)
    c = b + rng.randrange(9, 22)
    return a, b, c, c + rng.randrange(9, 22)


def read_key(clip, key):
    if key not in _KEYS:
        return {"frame": None, "previous": None, "next": None}
    i = _KEYS.index(key)
    frames = _frames(clip)
    return {
        "frame": frames[i],
        "previous": frames[i - 1] if i else None,
        "next": frames[i + 1] if i < len(frames) - 1 else None,
    }


def read_segment(clip, segment):
    rng = Random(f"stored-curve:{clip}:{segment}")
    curve = rng.choice(_CURVES)
    linked_keys = {
        key
        for key in segment.split("-")
        if key in "BC" and Random(f"tangent-link:{clip}:{key}").randrange(3) == 0
    }
    adjacent = ", ".join(
        other
        for other in _SEGMENTS
        if other != segment and linked_keys.intersection(other.split("-"))
    )
    return {"curve": curve, "linked_neighbors": adjacent or "none"}


def edit_segment(clip, segment, curve):
    if read_segment(clip, segment)["linked_neighbors"] != "none":
        return {"refused": "Editing a linked curve would affect another segment"}
    return {"curve": curve, "endpoint_keys_changed": False}


def move_key(clip, key, frame):
    detail = read_key(clip, key)
    if detail["frame"] is None:
        return {"refused": "Keyframe not found"}
    left, right = detail["previous"], detail["next"]
    frame = int(frame)
    if left is None or right is None or not left < frame < right:
        return {"refused": "Endpoint or move crosses a neighbor"}
    i = _KEYS.index(key)
    return {
        "frame": frame,
        "spans": f"{_KEYS[i - 1]}-{key}, {key}-{_KEYS[i + 1]}",
        "values_changed": False,
    }


def approved_curve(clip, segment):
    rng = Random(f"reviewed-curve:{clip}:{segment}")
    return {"curve": rng.choice(_CURVES)}


def _cases(rng, count, group=None):
    while count:
        clip = f"anim-{rng.randrange(16**6):06x}"
        segment = rng.choice(_SEGMENTS)
        key = rng.choice(_KEYS)
        curve = rng.choice(_CURVES)
        detail = read_key(clip, key)
        frame = rng.randrange(1, _frames(clip)[-1] + 8)
        observed = read_segment(clip, segment)
        timing = (
            "endpoint"
            if None in (detail["previous"], detail["next"])
            else "same_frame"
            if frame == detail["frame"]
            else "move"
            if detail["previous"] < frame < detail["next"]
            else "cross"
        )
        interpolation = (
            "same_curve"
            if curve == observed["curve"]
            else "linked"
            if observed["linked_neighbors"] != "none"
            else "change_curve"
        )
        audit = (
            "match"
            if approved_curve(clip, segment)["curve"] == observed["curve"]
            else "mismatch"
        )
        if group is None or group in (timing, interpolation, audit):
            yield {
                "clip": clip,
                "segment": segment,
                "key": key,
                "curve": curve,
                "frame": str(frame),
            }
            count -= 1


def _group(group):
    def cases(rng, count):
        yield from _cases(rng, count, group)

    return cases


_CLIP = Parameter(("clip", "timeline_id"))
_SEGMENT = Parameter(("segment", "key_span"))
_KEY = Parameter(("key", "keyframe_id"))
_SEGMENT_READ = Call(
    "segment", save_as="segment_info", clip="{clip}", segment="{segment}"
)
_KEY_READ = Call("key", save_as="key_info", clip="{clip}", key="{key}")
_APPROVED = Call("approved", save_as="approved", clip="{clip}", segment="{segment}")
_INTERPOLATE = User(
    (
        "Set {clip} segment {segment} to {curve} if needed and only if its neighbors won't change. Keep keys fixed.",
        "Please change the interpolation on {clip} / {segment} to {curve}. No timing or adjacent curve edits.",
        "Use {curve} just on {segment} of {clip}. Leave it alone if that would affect another segment or any keys.",
    )
)
_MOVE = User(
    (
        "Move {clip} key {key} to frame {frame} only if it's an interior key and stays between its neighbors. Keep values.",
        "Retime {key} to frame {frame} in {clip}. Don't cross or land on another key, move an endpoint, or change values.",
        "In {clip}, shift {key} to frame {frame} only if it stays strictly between its existing neighbors. Preserve values.",
    )
)
_AUDIT = User(
    (
        "Does {clip} segment {segment} use the interpolation we approved? Compare, don't edit.",
        "Verify the saved curve for {clip} / {segment} against the approved review notes.",
        "Check whether {segment} in {clip} matches the signed-off interpolation. Leave it untouched.",
    )
)

SCHEMA = Schema(
    id="animation_keyframe_interpolation_edit",
    offer_all_tools=True,
    tools=(
        Tool(
            "segment",
            ("read_segment_curve", "inspect_interpolation"),
            (
                "Read saved interpolation and linked neighbors.",
                "Get curve mode and adjacent segments tied to it.",
            ),
            (_CLIP, _SEGMENT),
        ),
        Tool(
            "key",
            ("read_key_window", "inspect_key_timing"),
            (
                "Read a key frame and its neighboring frames; null if absent.",
                "Find the key time and its immediate bounds.",
            ),
            (_CLIP, _KEY),
        ),
        Tool(
            "edit",
            ("set_segment_interpolation", "change_isolated_curve"),
            (
                "Set only an isolated segment's curve; leave keyframes intact.",
                "Edit unlinked interpolation without moving keys.",
            ),
            (_CLIP, _SEGMENT, Parameter(("curve", "interpolation"))),
        ),
        Tool(
            "move",
            ("move_interior_key", "set_keyframe_time"),
            (
                "Move an interior key within its neighbors, keeping values.",
                "Retime one key without collisions or endpoint edits.",
            ),
            (_CLIP, _KEY, Parameter(("frame", "new_frame"))),
        ),
        Tool(
            "approved",
            ("read_reviewed_curve", "get_approved_easing"),
            (
                "Read the curve in the independent review notes.",
                "Get the signed-off interpolation for a segment.",
            ),
            (_CLIP, _SEGMENT),
        ),
    ),
    tasks=(
        Task(
            "set_isolated_curve",
            (
                (
                    _INTERPOLATE,
                    _SEGMENT_READ,
                    Call("edit", clip="{clip}", segment="{segment}", curve="{curve}"),
                    Assistant(
                        (
                            "Set {segment} to {result.curve}; keys and neighboring curves stayed fixed.",
                        )
                    ),
                ),
            ),
            _group("change_curve"),
        ),
        Task(
            "preserve_linked_curves",
            (
                (
                    _INTERPOLATE,
                    _SEGMENT_READ,
                    Assistant(
                        (
                            "No edit: this segment is linked to {segment_info.linked_neighbors}, which would also change.",
                        )
                    ),
                ),
            ),
            _group("linked"),
        ),
        Task(
            "curve_already_selected",
            (
                (
                    _INTERPOLATE,
                    _SEGMENT_READ,
                    Assistant(
                        (
                            "{segment} already uses {segment_info.curve}. Nothing changed.",
                        )
                    ),
                ),
            ),
            _group("same_curve"),
        ),
        Task(
            "retime_interior_key",
            (
                (
                    _MOVE,
                    _KEY_READ,
                    Call("move", clip="{clip}", key="{key}", frame="{frame}"),
                    Assistant(
                        (
                            "Moved {key} to frame {result.frame}. Values stayed fixed, but both spans ({result.spans}) now have new durations.",
                        )
                    ),
                ),
            ),
            _group("move"),
        ),
        Task(
            "reject_endpoint_move",
            (
                (
                    _MOVE,
                    _KEY_READ,
                    Assistant(
                        (
                            "{key} is an endpoint at frame {key_info.frame}. I left it fixed.",
                        )
                    ),
                ),
            ),
            _group("endpoint"),
        ),
        Task(
            "reject_crossing_move",
            (
                (
                    _MOVE,
                    _KEY_READ,
                    Assistant(
                        (
                            "No move: frame {frame} must be strictly between {key_info.previous} and {key_info.next}.",
                        )
                    ),
                ),
            ),
            _group("cross"),
        ),
        Task(
            "key_already_at_frame",
            (
                (
                    _MOVE,
                    _KEY_READ,
                    Assistant(
                        ("{key} is already at frame {key_info.frame}. Nothing moved.",)
                    ),
                ),
            ),
            _group("same_frame"),
        ),
        Task(
            "inspect_underspecified_timing",
            (
                (
                    User(
                        (
                            "Take a look at timing for {key} in {clip}. I don't have a new frame yet.",
                            "Can you help retime {key} in {clip}? I'm not sure where to put it yet.",
                            "What's the current timing context for {clip} key {key} before I choose a change?",
                        )
                    ),
                    _KEY_READ,
                    Assistant(
                        (
                            "{key} is at {key_info.frame}; previous: {key_info.previous}, next: {key_info.next}. Nothing moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "confirm_reviewed_curve",
            (
                (
                    _AUDIT,
                    _APPROVED,
                    _SEGMENT_READ,
                    Assistant(
                        ("Yes. The notes and timeline both say {approved.curve}.",)
                    ),
                ),
            ),
            _group("match"),
        ),
        Task(
            "flag_curve_mismatch",
            (
                (
                    _AUDIT,
                    _APPROVED,
                    _SEGMENT_READ,
                    Assistant(
                        (
                            "Saved: {segment_info.curve}; approved: {approved.curve}. They differ. No edit made.",
                        )
                    ),
                ),
            ),
            _group("mismatch"),
        ),
    ),
)

SIMULATIONS = {
    "segment": (direct_case, read_segment),
    "key": (direct_case, read_key),
    "edit": (direct_case, edit_segment),
    "move": (direct_case, move_key),
    "approved": (direct_case, approved_curve),
}
