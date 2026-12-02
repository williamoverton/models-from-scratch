"""Transform signed grade vectors from a named frame into laid-out piece axes."""

from functools import partial
from itertools import product
import random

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


_DIRECTIONS = (False, True)
_SIGNS = tuple(product(_DIRECTIONS, repeat=2))
_STATES = (*_SIGNS, "unknown", "origin", "swapped")


def _records():
    rng = random.Random(844)
    dxs = (*range(-9, 0), *range(1, 10))
    dys = (*range(-10, 0), *range(1, 11))
    grid = list(product(dxs, dys, _STATES))
    refs = rng.sample(range(10000, 99999), 4 * len(grid))
    anchors = list(product(range(31, 49), range(17, 37)))
    rng.shuffle(anchors)
    for i, (dx, dy, state) in enumerate(grid):
        rule, layout, frame, spare = (str(n) for n in refs[4 * i : 4 * i + 4])
        source = tuple(axis + rng.choice("+-") for axis in rng.choice(("WC", "CW")))
        origin = anchors[i // len(_STATES)]
        seen_origin = origin
        seen = list(source)
        if state in _SIGNS:
            for j, reflect in enumerate(state):
                if reflect:
                    seen[j] = seen[j][0] + ("-" if seen[j][1] == "+" else "+")
        elif state == "unknown":
            for j in rng.choice(((0,), (1,), (0, 1))):
                seen[j] = "?"
        elif state == "origin":
            seen_origin = (origin[0] + rng.choice((-2, -1, 1, 2)), origin[1])
        else:
            seen.reverse()
        candidates = [
            (frame, origin),
            (spare, (origin[0], origin[1] + rng.randrange(1, 9))),
        ]
        rng.shuffle(candidates)
        yield (
            rule,
            (dx, dy),
            layout,
            (tuple(seen), seen_origin, candidates),
            frame,
            source,
            origin,
            spare,
        )


_VECTORS = {}
_LAYOUTS = {}
_FRAMES = {}
_CASES = []
for _rule, _vector, _layout, _observation, _frame, _axes, _origin, _spare in _records():
    _VECTORS[_rule] = _vector
    _LAYOUTS[_layout] = _observation
    _FRAMES[_frame] = (_axes, _origin)
    _spare_origin = next(origin for frame, origin in _observation[2] if frame == _spare)
    _FRAMES[_spare] = (_axes[::-1], _spare_origin)
    _CASES.append((_rule, _layout, _frame))


def _vector(rule):
    dx, dy = _VECTORS[rule]
    return {"dx": dx, "dy": dy}


def _frame(frame):
    axes, origin = _FRAMES[frame]
    return {"positive_XY": "/".join(axes), "origin_mm": f"{origin[0]},{origin[1]}"}


def _placed(layout):
    axes, origin, _ = _LAYOUTS[layout]
    return {"positive_XY": "/".join(axes), "origin_mm": f"{origin[0]},{origin[1]}"}


def _frames(layout):
    return {
        "frames_at_mm": "; ".join(
            f"{key}@{x},{y}" for key, (x, y) in _LAYOUTS[layout][2]
        )
    }


def _compare(layout, frame):
    source, origin = _FRAMES[frame]
    seen, seen_origin, _ = _LAYOUTS[layout]
    if "?" in seen:
        return "unknown"
    if seen_origin != origin:
        return "origin"
    if any(a[0] != b[0] for a, b in zip(source, seen)):
        return "swapped"
    return tuple(a != b for a, b in zip(source, seen))


def _offset(rule, reflections):
    dx, dy = (-d if flip else d for d, flip in zip(_VECTORS[rule], reflections))
    return f"{dx:+d},{dy:+d}"


def _preview(rule, layout, frame, offset):
    direction = _compare(layout, frame)
    if direction not in _SIGNS or offset != _offset(rule, direction):
        return {"status": "ineligible"}
    return {"status": "preview ready"}


def _cases(rng, count, *, states=None):
    eligible = [
        case for case in _CASES if states is None or _compare(*case[1:]) in states
    ]
    for rule, layout, frame in rng.sample(eligible, count):
        direction = _compare(layout, frame)
        axes = _LAYOUTS[layout][0]
        yield {
            "rule": rule,
            "layout": layout,
            "frame": frame,
            "offset": _offset(rule, direction) if direction in _SIGNS else None,
            "unknown_axes": " and ".join(
                axis for axis, observation in zip("XY", axes) if observation == "?"
            ),
        }


RULE = Parameter(("rule", "grade_rule"))
LAYOUT = Parameter(("layout", "placed_piece"))
FRAME = Parameter(("frame", "reference_frame"))
OFFSET = Parameter(("offset", "signed_xy_mm"))
GRADE = User(
    (
        "Interpret rule {rule} in frame {frame} and preview it on layout {layout} if the origins match and axes are known and unswapped.",
        "For layout {layout}, preview rule {rule} in frame {frame}. Require the same origin and identified, unswapped axes.",
        "Preview rule {rule} on {layout} from frame {frame}, reflecting axes as needed. Stop if the origins differ or the axis pairing is unclear or swapped.",
    )
)
REF = Call("frame", frame="{frame}", save_as="reference")
OBS = Call("placed", layout="{layout}", save_as="observed")


def _trace(state):
    if state == "unknown":
        return (
            GRADE,
            REF,
            OBS,
            Assistant(
                (
                    "Please confirm the positive layout direction for {unknown_axes}. No preview with an unknown orientation.",
                )
            ),
        )
    if state == "origin":
        return (
            GRADE,
            REF,
            OBS,
            Assistant(
                (
                    "Frame origin {reference.origin_mm} differs from the observed {observed.origin_mm}. No preview.",
                )
            ),
        )
    if state == "swapped":
        return (
            GRADE,
            REF,
            OBS,
            Assistant(
                (
                    "The warp and cross axes are swapped. That's not an axis reflection, so I didn't preview.",
                )
            ),
        )
    return (
        GRADE,
        REF,
        OBS,
        Call("vector", rule="{rule}", save_as="vector"),
        Call(
            "preview",
            rule="{rule}",
            layout="{layout}",
            frame="{frame}",
            offset="{offset}",
        ),
        Assistant(
            (
                "Preview ready for {layout}: signed X,Y offset {offset} mm. No grade applied.",
            )
        ),
    )


SIMULATIONS = {
    "vector": (direct_case, _vector),
    "frame": (direct_case, _frame),
    "placed": (direct_case, _placed),
    "frames": (direct_case, _frames),
    "preview": (direct_case, _preview),
}
SCHEMA = Schema(
    id="garment_grade_rule_reference_frame",
    tools=(
        Tool(
            "vector",
            ("read_grade_vector", "rule_delta"),
            (
                "Read a rule's signed X/Y deltas in mm.",
                "Look up the rule-space displacement.",
            ),
            (RULE,),
        ),
        Tool(
            "frame",
            ("read_reference_frame", "frame_axes"),
            (
                "Read frame origin and positive X/Y (W=warp, C=cross).",
                "Get the frame's anchor and signed warp/cross axis directions.",
            ),
            (FRAME,),
        ),
        Tool(
            "placed",
            ("read_layout_marks", "observed_axes"),
            (
                "Read independently surveyed origin and positive X/Y; ? is unknown.",
                "Read placed-piece anchor and measured warp/cross directions.",
            ),
            (LAYOUT,),
        ),
        Tool(
            "frames",
            ("list_layout_frames", "available_grade_frames"),
            (
                "List candidate frames and anchors for a layout.",
                "Find the frame choices and their mm origins.",
            ),
            (LAYOUT,),
        ),
        Tool(
            "preview",
            ("preview_rule_offset", "stage_grade_vector"),
            (
                "Preview a layout displacement as signed X,Y mm, no apply.",
                "Stage a read-only preview from a signed X,Y mm offset.",
            ),
            (RULE, LAYOUT, FRAME, OFFSET),
        ),
    ),
    tasks=(
        *(
            Task(f"preview_{label}", (_trace(state),), partial(_cases, states=(state,)))
            for label, state in zip(
                (
                    "same",
                    "reflect_y",
                    "reflect_x",
                    "reflect_both",
                    "unknown",
                    "origin",
                    "swapped",
                ),
                _STATES,
            )
        ),
        Task(
            "frame_needed",
            (
                (
                    User(
                        (
                            "I want to use rule {rule} on {layout}, but haven't picked a frame. What are my choices?",
                            "Show the available frames for {layout} before I decide how to interpret rule {rule}.",
                            "I haven't designated a frame for {layout}. List the options; don't preview rule {rule} yet.",
                        )
                    ),
                    Call("frames", layout="{layout}"),
                    Assistant(
                        ("Choices: {result.frames_at_mm}. Which frame should I use?",)
                    ),
                ),
            ),
            partial(_cases, states=((True, True),)),
        ),
        Task(
            "inspect_vector",
            (
                (
                    User(
                        (
                            "What's the raw X/Y movement in rule {rule} before any axis conversion?",
                            "Show the signed mm deltas on rule {rule}, not a transformed preview.",
                            "Read the vector stored in rule {rule}; leave it in rule coordinates.",
                        )
                    ),
                    Call("vector", rule="{rule}"),
                    Assistant(("Rule delta: X={result.dx}, Y={result.dy} mm.",)),
                ),
            ),
            partial(_cases, states=((False, False),)),
        ),
    ),
    offer_all_tools=True,
)
