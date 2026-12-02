"""Attach separate observations only to the confirmed glyph feature."""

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


_FEATURES = (
    ("n", "shoulder crest", "entry hairline"),
    ("m", "last shoulder", "first shoulder"),
    ("o", "closing join", "left curve"),
    ("h", "arch exit", "ascender loop"),
    ("g", "descender return", "upper bowl"),
    ("r", "shoulder notch", "entry ramp"),
)
_VISUAL = (
    "ink pools at the turn",
    "outer edge feathers",
    "white gap narrows",
    "contour flattens",
    "edge looks scalloped",
    "joins above guide",
)
_MOTION = (
    "nib pauses on release",
    "wrist turns before lift",
    "pressure rises late",
    "hand accelerates into curve",
    "nib rotates as it lands",
    "pen lifts before easing",
)

_rng = Random(69381)
_ROWS, _MARKS, _PACKETS, _SAVED = {}, {}, {}, {}
_refs = iter(f"{n:05x}" for n in _rng.sample(range(0x10000, 0xFFFFF), 4500))
for _ref, _mark, _other, _packet, _receipt in zip(
    _refs, _refs, _refs, _refs, _refs, strict=True
):
    _glyph, _feature, _neighbor = _rng.choice(_FEATURES)
    _crop = _rng.choice(
        (
            "entrance study",
            "curve drill",
            "spacing strip",
            "warmup sample",
            "slow copy",
            "final line",
        )
    )
    _shape, _motion = _rng.choice(_VISUAL), _rng.choice(_MOTION)
    # Build equal-sized cohorts; opaque references are sampled independently of the evidence.
    _confirmed, _separate = ((True, True), (False, True), (True, False))[len(_ROWS) % 3]
    _marks = [f"{_mark}: {_glyph} {_feature}", f"{_other}: {_glyph} {_neighbor}"]
    _rng.shuffle(_marks)
    _ROWS[_ref] = (_crop, _marks, _glyph, _feature, _mark if _confirmed else None)
    _MARKS[_mark] = (
        _shape,
        _motion if _separate else None,
        _packet if _confirmed and _separate else None,
    )
    _MARKS[_other] = (_rng.choice(_VISUAL), _rng.choice(_MOTION), None)
    if _confirmed and _separate:
        _PACKETS[_packet] = (_receipt, _mark, _shape, _motion)
        _SAVED[_receipt] = (
            _other if _rng.randrange(8) == 0 else _mark,
            _shape,
            "" if _rng.randrange(7) == 0 else _motion,
        )


def _inventory(sheet):
    crop, marks, _, _, _ = _ROWS[sheet]
    return {"crop": crop, "marks": "; ".join(marks)}


def _locate(sheet, glyph_feature):
    crop, marks, glyph, feature, mark = _ROWS[sheet]
    if glyph_feature != f"{glyph} {feature}" or mark is None:
        return {
            "finding": f"{crop}: the pointer could refer to either mark ({'; '.join(marks)}). No confirmed match."
        }
    return {"mark": mark, "finding": f"{crop}: {mark} points to the {glyph} {feature}."}


def _notes(mark):
    shape, motion, packet = _MARKS[mark]
    result = {"shape": shape, "motion": motion or "not separately recorded"}
    if packet is not None:
        result.update(packet=packet)
    return result


def _attach(packet):
    return {"receipt": _PACKETS[packet][0]}


def _verify(receipt, mark, shape, motion):
    seen_mark, seen_shape, seen_motion = _SAVED[receipt]
    if (seen_mark, seen_shape, seen_motion) == (mark, shape, motion):
        return {"finding": "The stored mark and both separate observations match."}
    return {
        "finding": f"Readback differs: {seen_mark}; shape: {seen_shape}; motion: {seen_motion or 'missing'}."
    }


def _cases(rng, count, *, mode):
    population = {
        "inventory": tuple(_ROWS),
        "locate": tuple(_ROWS),
        "notes": tuple(_MARKS),
        "attach": tuple(
            ref for ref, row in _ROWS.items() if row[4] and _MARKS[row[4]][2]
        ),
        "scope_gap": tuple(ref for ref, row in _ROWS.items() if not row[4]),
        "note_gap": tuple(
            ref for ref, row in _ROWS.items() if row[4] and not _MARKS[row[4]][2]
        ),
        "verify": tuple(_PACKETS),
    }[mode]
    for ref in rng.sample(population, count):
        if mode == "notes":
            yield {"mark": ref}
        elif mode == "verify":
            receipt, mark, shape, motion = _PACKETS[ref]
            yield dict(receipt=receipt, mark=mark, shape=shape, motion=motion)
        else:
            _, _, glyph, feature, _ = _ROWS[ref]
            yield {"sheet": ref, "glyph_feature": f"{glyph} {feature}"}


_REQUEST = User(
    (
        "On {sheet}, attach the shape and movement notes separately to {glyph_feature} only if its pointer is confirmed and both notes exist. Verify the saved entry.",
        "For {glyph_feature} on {sheet}, save and check the two observations if the mark is unambiguous and both sources have notes. Don't merge them.",
        "If the mark on {sheet} for {glyph_feature} is confirmed and there are distinct contour and pen-motion observations, attach both separately and verify. Otherwise leave it alone.",
    )
)
_LOCATE = Call(
    "locate", sheet="{sheet}", glyph_feature="{glyph_feature}", save_as="target"
)
_NOTES = Call("notes", mark="{target.mark}", save_as="observed")
_VERIFY = Call(
    "verify", receipt="{receipt}", mark="{mark}", shape="{shape}", motion="{motion}"
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("inventory", _inventory),
        ("locate", _locate),
        ("notes", _notes),
        ("attach", _attach),
        ("verify", _verify),
    )
}


def _tool(key, names, descriptions, *params):
    return Tool(key, names, descriptions, tuple(Parameter(p) for p in params))


_SHEET = ("sheet", "sample_ref")
_MARK = ("mark", "stroke_marker")
_FEATURE = ("glyph_feature", "letter_and_feature")
_RECEIPT = ("receipt", "saved_feedback")
_SHAPE = ("shape", "expected_contour_note")
_MOTION_NOTE = ("motion", "expected_pen_note")

SCHEMA = Schema(
    "calligraphy_teaching_stroke_feedback_scope",
    (
        _tool(
            "inventory",
            ("list_sheet_marks", "read_sample_markers"),
            (
                "List annotated features on a practice sheet.",
                "Read the sheet crop label and marker inventory.",
            ),
            _SHEET,
        ),
        _tool(
            "locate",
            ("resolve_feature_pointer", "match_glyph_feature"),
            (
                "Resolve a pointer to the named letter feature without guessing.",
                "Check whether the glyph feature has a confirmed marker.",
            ),
            _SHEET,
            _FEATURE,
        ),
        _tool(
            "notes",
            ("read_stroke_observations", "get_marker_notes"),
            (
                "Read distinct shape and motion notes for a marker.",
                "Retrieve the two observation channels and any eligible attachment packet.",
            ),
            _MARK,
        ),
        _tool(
            "attach",
            ("attach_stroke_feedback", "save_marker_observations"),
            (
                "Attach an eligible observation packet without merging notes.",
                "Save both authorized observations on their confirmed mark.",
            ),
            ("packet", "feedback_draft"),
        ),
        _tool(
            "verify",
            ("verify_feedback_receipt", "compare_saved_marker_notes"),
            (
                "Compare stored marker, shape and motion with expectations.",
                "Independently read back a saved pair and its target.",
            ),
            _RECEIPT,
            _MARK,
            _SHAPE,
            _MOTION_NOTE,
        ),
    ),
    (
        Task(
            "sheet_index",
            (
                (
                    User(
                        (
                            "List all marked features on {sheet}.",
                            "Which marks are on sheet {sheet}?",
                            "Show the annotation inventory for {sheet}, not the feedback.",
                        )
                    ),
                    Call("inventory", sheet="{sheet}"),
                    Assistant(("{result.crop}: {result.marks}.",)),
                ),
            ),
            partial(_cases, mode="inventory"),
        ),
        Task(
            "pointer_only",
            (
                (
                    User(
                        (
                            "Resolve {glyph_feature} on {sheet}; don't attach anything.",
                            "Which mark, if any, is confirmed for {glyph_feature} on {sheet}?",
                            "Find the pointer for {glyph_feature} on {sheet} without editing.",
                        )
                    ),
                    _LOCATE,
                    Assistant(("{target.finding}",)),
                ),
            ),
            partial(_cases, mode="locate"),
        ),
        Task(
            "separate_notes",
            (
                (
                    User(
                        (
                            "Read out the two observation channels for mark {mark}.",
                            "What is recorded about contour and pen movement at {mark}?",
                            "Show feedback for {mark}, keeping shape and motion apart.",
                        )
                    ),
                    Call("notes", mark="{mark}"),
                    Assistant(("Shape: {result.shape}. Motion: {result.motion}.",)),
                ),
            ),
            partial(_cases, mode="notes"),
        ),
        Task(
            "attach_confirmed_pair",
            (
                (
                    _REQUEST,
                    _LOCATE,
                    _NOTES,
                    Call("attach", packet="{observed.packet}", save_as="saved"),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        mark="{target.mark}",
                        shape="{observed.shape}",
                        motion="{observed.motion}",
                    ),
                    Assistant(("Receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="attach"),
        ),
        Task(
            "withhold_ambiguous_scope",
            ((_REQUEST, _LOCATE, Assistant(("{target.finding} Nothing attached.",))),),
            partial(_cases, mode="scope_gap"),
        ),
        Task(
            "withhold_missing_observation",
            (
                (
                    _REQUEST,
                    _LOCATE,
                    _NOTES,
                    Assistant(
                        (
                            "The shape note says '{observed.shape}', but motion is {observed.motion}. Nothing attached.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="note_gap"),
        ),
        Task(
            "standalone_readback",
            (
                (
                    User(
                        (
                            "Check {receipt}: marker {mark}, shape '{shape}', motion '{motion}'. Don't edit.",
                            "Verify that {receipt} stores '{shape}' as shape and '{motion}' as motion on {mark}.",
                            "Does {receipt} match mark {mark} with contour '{shape}' and pen note '{motion}'?",
                        )
                    ),
                    _VERIFY,
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="verify"),
        ),
    ),
    offer_all_tools=True,
)
