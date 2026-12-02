"""Classify exact rectangle intersections before consulting any relevant contact rule."""

from functools import partial
from hashlib import blake2s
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


_BOUNDARIES = ("edge", "vertex")
_AXIS_PAIRS = (
    ("overlap", "overlap"),
    ("meet", "overlap"),
    ("meet", "meet"),
    ("gap", "meet"),
    ("gap", "overlap"),
    ("gap", "gap"),
)


def _intervals(rng, relation):
    if relation == "meet":
        lo, middle, hi = sorted(rng.sample(range(9), 3))
        intervals = ((lo, middle), (middle, hi))
    elif relation == "gap":
        a, b, c, d = sorted(rng.sample(range(9), 4))
        intervals = ((a, b), (c, d))
    else:
        while True:
            a, b = sorted(rng.sample(range(9), 2))
            c, d = sorted(rng.sample(range(9), 2))
            if max(a, c) < min(b, d):
                intervals = ((a, b), (c, d))
                break
    return intervals[::-1] if rng.randrange(2) else intervals


def _rect(rect):
    x1, y1, x2, y2 = rect
    return f"{x1},{y1}:{x2},{y2}"


def _parse(rect):
    return tuple(map(int, rect.replace(":", ",").split(",")))


def _fixture(board):
    rng = Random(f"rectangle pair:{board}")
    x_relation, y_relation = rng.choice(_AXIS_PAIRS)
    if rng.randrange(2):
        x_relation, y_relation = y_relation, x_relation
    columns = _intervals(rng, x_relation)
    rows = _intervals(rng, y_relation)
    return tuple(_rect((x1, y1, x2, y2)) for (x1, x2), (y1, y2) in zip(columns, rows))


def read_layout(board):
    left, right = _fixture(board)
    return {"first": left, "second": right}


def classify_contact(first, second):
    ax, ay, bx, by = _parse(first)
    cx, cy, dx, dy = _parse(second)
    x1, y1, x2, y2 = max(ax, cx), max(ay, cy), min(bx, dx), min(by, dy)
    width, height = x2 - x1, y2 - y1
    if width < 0 or height < 0:
        return {"contact": "disjoint", "evidence": "empty intersection"}
    if width > 0 and height > 0:
        return {"contact": "area", "evidence": f"{width * height} square units"}
    if width == height == 0:
        return {"contact": "vertex", "evidence": f"point {x1},{y1}"}
    return {"contact": "edge", "evidence": f"segment {_rect((x1, y1, x2, y2))}"}


def read_boundary_rule(board, contact):
    if contact not in _BOUNDARIES:
        return "not a boundary contact"
    rng = Random(f"published {contact} policy:{board}")
    return rng.choice(("allowed", "allowed", "forbidden", "unspecified"))


def _receipt(board, first, second):
    return blake2s(f"{board}/{first}/{second}".encode(), digest_size=5).hexdigest()


def _legal(board, first, second):
    kind = classify_contact(first, second)["contact"]
    return kind == "disjoint" or (
        kind in _BOUNDARIES and read_boundary_rule(board, kind) == "allowed"
    )


def save_layout(board, first, second):
    if (first, second) != _fixture(board) or not _legal(board, first, second):
        return {"status": "not accepted"}
    return {"status": "accepted", "receipt": _receipt(board, first, second)}


def read_placement_survey(board, receipt):
    first, second = _fixture(board)
    if receipt != _receipt(board, first, second) or not _legal(board, first, second):
        return {"observed": "receipt not found"}
    finding = Random(f"independent measured layout:{board}").choice(
        ("match", "match", "shift", "missing")
    )
    if finding == "missing":
        return {"observed": "not available"}
    if finding == "shift":
        x1, y1, x2, y2 = _parse(second)
        shift = 1 if x2 < 8 else -1
        second = _rect((x1 + shift, y1, x2 + shift, y2))
    return {"observed": f"{first}; {second}"}


def cases(rng, count, *, category="any"):
    seen = set()
    for number in rng.sample(range(100000, 999999), 16000):
        board = f"Q{number}"
        first, second = _fixture(board)
        contact = classify_contact(first, second)["contact"]
        rule = read_boundary_rule(board, contact) if contact in _BOUNDARIES else None
        outcome = rule if rule is not None else contact
        if category not in ("any", outcome) and not (
            category == "boundary" and contact in _BOUNDARIES
        ):
            continue
        signature = first, second
        if signature in seen:
            continue
        seen.add(signature)
        fields = {"board": board, "first": first, "second": second, "contact": contact}
        if category in ("disjoint", "allowed"):
            observed = read_placement_survey(board, _receipt(board, first, second))[
                "observed"
            ]
            fields["audit"] = (
                "Survey matches both submitted rectangles."
                if observed == f"{first}; {second}"
                else "Survey does not confirm both submitted rectangles."
            )
        yield fields
        count -= 1
        if not count:
            return


_CLASSIFY = Call("classify", save_as="geometry", first="{first}", second="{second}")
_POLICY = Call("policy", save_as="rule", board="{board}", contact="{geometry.contact}")
_SAVE = Call("save", save_as="ack", board="{board}", first="{first}", second="{second}")
_SURVEY = Call("survey", board="{board}", receipt="{ack.receipt}")
_CONDITIONAL = User(
    (
        "On {board}, submit the proposed rectangles {first} and {second} only if they don't overlap in area and any touch is expressly allowed. Then verify the surveyed pair.",
        "Place {first} and {second} as proposed on {board} if legal: no area overlap, and use the matching boundary rule if they touch. If submitted, check the survey.",
        "Check the pending pair on {board}, {first} then {second}. Record only disjoint or explicitly permitted touching rectangles; verify if recorded.",
    )
)

SCHEMA = Schema(
    id="puzzle_geometry_overlap_boundary_policy",
    offer_all_tools=True,
    tools=(
        Tool(
            "layout",
            ("read_pending_rectangles", "inspect_rectangle_layout"),
            (
                "Read both proposed rectangles as min:max corners.",
                "Show the pending pair without classifying contact.",
            ),
            (Parameter(("board", "layout_ref")),),
        ),
        Tool(
            "classify",
            ("classify_rectangle_contact", "intersect_puzzle_rectangles"),
            (
                "Classify two x,y:x,y rectangles as disjoint, vertex, edge or area.",
                "Compute the geometric intersection, independent of policy.",
            ),
            (Parameter(("first", "rectangle_a")), Parameter(("second", "rectangle_b"))),
        ),
        Tool(
            "policy",
            ("read_contact_policy", "lookup_touch_rule"),
            (
                "Read the board rule for edge or vertex contact only.",
                "Get allowed, forbidden or unspecified for one boundary type.",
            ),
            (
                Parameter(("board", "layout_ref")),
                Parameter(("contact", "boundary_type")),
            ),
        ),
        Tool(
            "save",
            ("record_legal_rectangles", "submit_rectangle_pair"),
            (
                "Submit an authorized legal pair and return its survey receipt.",
                "Record the exact pending pair only if legal.",
            ),
            (
                Parameter(("board", "layout_ref")),
                Parameter(("first", "rectangle_a")),
                Parameter(("second", "rectangle_b")),
            ),
        ),
        Tool(
            "survey",
            ("read_rectangle_survey", "lookup_measured_pair"),
            (
                "Read independently observed rectangles in submission order.",
                "Find measured corner pairs by board and opaque receipt.",
            ),
            (Parameter(("board", "layout_ref")), Parameter(("receipt", "survey_ref"))),
        ),
    ),
    tasks=(
        Task(
            "layout_intake",
            (
                (
                    User(
                        (
                            "Show the pending rectangle coordinates on {board}; I'm not deciding on placement yet.",
                            "What are the proposed rectangle corners on {board}? No classification needed.",
                            "Read the current proposal on {board}. Don't submit it or evaluate the rule.",
                        )
                    ),
                    Call("layout", board="{board}"),
                    Assistant(
                        (
                            "Proposed rectangles: {result.first}; {result.second}. Nothing recorded.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "geometry_only",
            (
                (
                    User(
                        (
                            "Classify contact between {first} and {second}, just the geometry.",
                            "What intersection do rectangles {first} and {second} have: area, edge, vertex, or none?",
                            "Calculate how {first} meets {second}. Don't assume a boundary rule.",
                        )
                    ),
                    _CLASSIFY,
                    Assistant(("Contact: {geometry.contact} ({geometry.evidence}).",)),
                ),
            ),
            cases,
        ),
        Task(
            "specific_boundary_policy",
            (
                (
                    User(
                        (
                            "Our drawing shows {contact} contact for {first} and {second} on {board}. What's the rule for that type?",
                            "For {board} check just the {contact} rule. The rectangles {first} and {second} were already measured.",
                            "Given the measured {contact} between {first} and {second}, read the corresponding policy on {board}.",
                        )
                    ),
                    Call("policy", board="{board}", contact="{contact}"),
                    Assistant(
                        (
                            "The {contact} rule on {board} is {result}. Nothing recorded.",
                        )
                    ),
                ),
            ),
            partial(cases, category="boundary"),
        ),
        Task(
            "touch_preview",
            (
                (
                    User(
                        (
                            "These proposed rectangles are touching, {first} and {second} on {board}. Identify the contact and check its rule, but don't submit.",
                            "For {board}, assess the boundary contact between {first} and {second} under its matching rule. Read only.",
                            "Check which touch rule applies to {first} and {second} on {board} and look it up. Don't record the pair.",
                        )
                    ),
                    _CLASSIFY,
                    _POLICY,
                    Assistant(
                        (
                            "{geometry.contact} contact ({geometry.evidence}); that contact is {rule} on {board}. Nothing recorded.",
                        )
                    ),
                ),
            ),
            partial(cases, category="boundary"),
        ),
        Task(
            "submit_disjoint",
            (
                (
                    _CONDITIONAL,
                    _CLASSIFY,
                    _SAVE,
                    _SURVEY,
                    Assistant(
                        (
                            "Disjoint; no touch rule needed. Submission accepted. Survey: {result.observed}. {audit}",
                        )
                    ),
                ),
            ),
            partial(cases, category="disjoint"),
        ),
        Task(
            "submit_allowed_touch",
            (
                (
                    _CONDITIONAL,
                    _CLASSIFY,
                    _POLICY,
                    _SAVE,
                    _SURVEY,
                    Assistant(
                        (
                            "{geometry.contact} contact ({geometry.evidence}) is allowed. Submission accepted. Survey: {result.observed}. {audit}",
                        )
                    ),
                ),
            ),
            partial(cases, category="allowed"),
        ),
        Task(
            "block_area_overlap",
            (
                (
                    _CONDITIONAL,
                    _CLASSIFY,
                    Assistant(
                        (
                            "Nothing recorded: overlap covers {geometry.evidence}. A touch rule cannot allow area overlap.",
                        )
                    ),
                ),
            ),
            partial(cases, category="area"),
        ),
        Task(
            "block_forbidden_touch",
            (
                (
                    _CONDITIONAL,
                    _CLASSIFY,
                    _POLICY,
                    Assistant(
                        (
                            "Nothing recorded: {geometry.contact} contact ({geometry.evidence}) is forbidden.",
                        )
                    ),
                ),
            ),
            partial(cases, category="forbidden"),
        ),
        Task(
            "block_missing_rule",
            (
                (
                    _CONDITIONAL,
                    _CLASSIFY,
                    _POLICY,
                    Assistant(
                        (
                            "Nothing recorded: {geometry.contact} contact ({geometry.evidence}) has no rule on file; it isn't expressly allowed.",
                        )
                    ),
                ),
            ),
            partial(cases, category="unspecified"),
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("layout", read_layout),
        ("classify", classify_contact),
        ("policy", read_boundary_rule),
        ("save", save_layout),
        ("survey", read_placement_survey),
    )
}
