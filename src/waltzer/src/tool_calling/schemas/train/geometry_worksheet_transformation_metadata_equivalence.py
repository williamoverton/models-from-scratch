"""Compare recorded rotations without transforming any worksheet figure."""

from functools import partial
from itertools import product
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


_CENTERS = ("O", "P", "grid origin", "marked pivot")
_ANGLES = (-150, -120, -90, -60, -45, 30, 45, 60, 90, 120, 150, 180)
_SOURCES = ("author", "proof")
_RULES = {
    "CCW+": "positive is counterclockwise",
    "CW+": "positive is clockwise",
    "CCW": "follow the written direction",
    "CW": "follow the written direction",
    "unset": "no sign convention stated",
}
_SCOPES = tuple(
    product((str(n) for n in range(3, 24)), ("I", "II", "III"), ("R2", "R4"))
)
_rng = Random(62413)
_SNAPSHOTS = {}
_REFS = {}


def _notations(center, angle, rule):
    if angle is None:
        return f"center {center or 'unstated'}; angle unstated"
    if rule in ("CCW", "CW"):
        turn = f"{angle} deg {rule}"
    else:
        turn = f"{angle:+d} deg ({_RULES[rule]})"
    return f"center {center or 'unstated'}; {turn}"


_ids = iter(_rng.sample(range(4096, 65536), len(_SCOPES) * len(_SOURCES)))
for _scope in _SCOPES:
    _center = _rng.choice(_CENTERS)
    _issue = _rng.choice(
        (
            "match",
            "match",
            "angle",
            "center",
            "both",
            "no center",
            "no angle",
            "no rule",
            "no rule half-turn",
            "no rule mismatch",
        )
    )
    if _issue == "no rule half-turn":
        _angle = 180
    else:
        _angle = _rng.choice(
            tuple(angle for angle in _ANGLES if _issue != "no rule" or angle % 180)
        )
    for _source in _SOURCES:
        _c, _a = _center, _angle
        _rule = _rng.choice(("CCW+", "CW+", "explicit"))
        if _source == "proof":
            if _issue in ("angle", "both"):
                _a = -_angle if abs(_angle) != 180 else 90
            if _issue in ("center", "both"):
                _c = _rng.choice(tuple(c for c in _CENTERS if c != _center))
            elif _issue == "no center":
                _c = None
            elif _issue in ("no rule", "no rule half-turn", "no rule mismatch"):
                _rule = "unset"
                if _issue == "no rule mismatch":
                    _a = _rng.choice(
                        tuple(
                            angle
                            for angle in _ANGLES
                            if angle % 360 not in (_angle % 360, -_angle % 360)
                        )
                    )
            elif _issue == "no angle":
                _a = None
            elif _issue == "match" and _rng.randrange(2):
                _a += 360
        if _rule == "explicit":
            _rule = "CCW" if (_a if _a is not None else _angle) >= 0 else "CW"
            _a = abs(_a) if _a is not None else None
        elif _rule == "CW+" and _a is not None:
            _a = -_a
        _ref = f"t{next(_ids):x}"
        _REFS[_scope, _source] = _ref
        _SNAPSHOTS[_ref] = (_scope, _source, _c, _a, _rule)


def _read(page, figure, revision, *, source):
    ref = _REFS[(page, figure, revision), source]
    _, _, center, angle, rule = _SNAPSHOTS[ref]
    return {"ref": ref, "metadata": _notations(center, angle, rule)}


def _legend(page, figure, revision, source):
    ref = _REFS[(page, figure, revision), source]
    return {"legend": _RULES[_SNAPSHOTS[ref][-1]]}


def _compare(author_ref, proof_ref):
    author_scope, author_source, author_center, author_turn, author_rule = _SNAPSHOTS[
        author_ref
    ]
    proof_scope, proof_source, proof_center, proof_turn, proof_rule = _SNAPSHOTS[
        proof_ref
    ]
    if author_scope != proof_scope or (author_source, proof_source) != _SOURCES:
        raise ValueError(
            "Comparison requires paired source snapshots for one exact scope"
        )
    if proof_center is None:
        finding = "Unresolved: the proof omits the center."
    elif proof_turn is None:
        finding = "Unresolved: the proof omits the angle."
    else:
        same_pivot = author_center == proof_center
        author_ccw = -author_turn if author_rule in ("CW", "CW+") else author_turn
        proof_ccw = -proof_turn if proof_rule in ("CW", "CW+") else proof_turn
        author_turn_mod = author_ccw % 360
        possible_turns = (
            {proof_turn % 360, -proof_turn % 360}
            if proof_rule == "unset"
            else {proof_ccw % 360}
        )
        matching_turn = author_turn_mod in possible_turns
        if not same_pivot:
            finding = (
                "Different documented centers."
                if matching_turn
                else "Different documented centers and turns."
            )
        elif not matching_turn:
            finding = (
                "The proof omits its sign convention, but neither interpretation matches."
                if proof_rule == "unset"
                else "Different documented turns."
            )
        elif len(possible_turns) > 1:
            finding = "Unresolved: the proof omits its sign convention and only one interpretation matches."
        elif proof_rule == "unset":
            finding = "Equivalent: same center, and the missing proof convention cannot change this turn."
        else:
            finding = "Equivalent: same center and same turn modulo 360 degrees."
    return {"finding": finding}


def _center(page, figure, revision, source):
    ref = _REFS[(page, figure, revision), source]
    center = _SNAPSHOTS[ref][2]
    return {
        "finding": f"Recorded center: {center}." if center else "No center is recorded."
    }


def _cases(rng, count):
    for page, figure, revision in rng.choices(_SCOPES, k=count):
        yield dict(
            page=page, figure=figure, revision=revision, source=rng.choice(_SOURCES)
        )


_EXACT = dict(page="{page}", figure="{figure}", revision="{revision}")
_SCOPE = (
    Parameter(("page", "sheet_page")),
    Parameter(("figure", "diagram")),
    Parameter(("revision", "edition")),
)
_SOURCE = Parameter(("source", "document_side"))
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("author", partial(_read, source="author")),
        ("proof", partial(_read, source="proof")),
        ("legend", _legend),
        ("compare", _compare),
        ("center", _center),
    )
}

SCHEMA = Schema(
    "geometry_worksheet_transformation_metadata_equivalence",
    (
        Tool(
            "author",
            ("read_author_rotation", "get_draft_transform"),
            (
                "Read the author's rotation record.",
                "Get a snapshot of the draft transformation.",
            ),
            _SCOPE,
        ),
        Tool(
            "proof",
            ("read_proof_rotation", "get_print_transform"),
            (
                "Read the proof's rotation record.",
                "Get a snapshot of the proof transformation.",
            ),
            _SCOPE,
        ),
        Tool(
            "legend",
            ("read_turn_legend", "get_rotation_notation"),
            (
                "Read the declared direction convention.",
                "Look up how the source denotes rotation direction.",
            ),
            (*_SCOPE, _SOURCE),
        ),
        Tool(
            "compare",
            ("compare_rotation_records", "check_turn_equivalence"),
            (
                "Compare author and proof snapshots for equivalence or missing controls.",
                "Check two recorded turns for the same center and rotation.",
            ),
            (
                Parameter(("author_ref", "draft_snapshot")),
                Parameter(("proof_ref", "proof_snapshot")),
            ),
        ),
        Tool(
            "center",
            ("read_recorded_center", "lookup_pivot_field"),
            (
                "Read only the documented rotation center.",
                "Check a source for its pivot entry.",
            ),
            (*_SCOPE, _SOURCE),
        ),
    ),
    (
        Task(
            "compare_documented_turns",
            (
                (
                    User(
                        (
                            "Page {page}, fig. {figure}, {revision}: do the author and proof document equivalent rotations? Flag any missing control.",
                            "Cross-check author vs proof for p. {page} fig. {figure} ({revision}). Same recorded center and turn, or not enough information?",
                            "For {revision}, page {page}, figure {figure}, compare the rotation metadata in author and proof. Don't rotate the figure.",
                        )
                    ),
                    Call("author", save_as="draft", **_EXACT),
                    Call("proof", save_as="print_record", **_EXACT),
                    Call(
                        "compare",
                        author_ref="{draft.ref}",
                        proof_ref="{print_record.ref}",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_author",
            (
                (
                    User(
                        (
                            "Read the author's rotation entry for p. {page}, fig. {figure}, {revision}.",
                            "What's recorded about the turn in the draft, page {page} figure {figure} ({revision})?",
                            "Pull the rotation metadata from the author copy alone: {revision}, page {page}, figure {figure}.",
                        )
                    ),
                    Call("author", **_EXACT),
                    Assistant(("Author entry: {result.metadata}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_proof",
            (
                (
                    User(
                        (
                            "Read the printed proof's rotation entry for p. {page}, fig. {figure}, {revision}.",
                            "For page {page} fig. {figure} ({revision}), what's explicitly recorded about the turn in the proof?",
                            "Pull just the proof metadata on rotation, {revision}, page {page}, figure {figure}.",
                        )
                    ),
                    Call("proof", **_EXACT),
                    Assistant(("Proof entry: {result.metadata}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_direction_legend",
            (
                (
                    User(
                        (
                            "On the {source} side for page {page}, fig. {figure}, {revision}, how is rotation direction denoted?",
                            "What's the angle sign convention, if any, in the {source} entry for {revision}, p. {page}, fig. {figure}?",
                            "Read only the rotation notation rule for p. {page} figure {figure}, {revision}, source {source}.",
                        )
                    ),
                    Call("legend", source="{source}", **_EXACT),
                    Assistant(("Direction notation: {result.legend}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_pivot_only",
            (
                (
                    User(
                        (
                            "Do we have a recorded center on the {source} side for page {page}, figure {figure}, {revision}? Don't infer one.",
                            "Check only the pivot field for p. {page} fig. {figure} ({revision}), source {source}.",
                            "What center does the {source} explicitly name at {revision}, page {page}, figure {figure}? Leave it unknown if blank.",
                        )
                    ),
                    Call("center", source="{source}", **_EXACT),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
