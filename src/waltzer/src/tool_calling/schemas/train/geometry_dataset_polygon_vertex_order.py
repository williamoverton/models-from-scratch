"""Read polygon order in its declared frame without rewriting source vertices."""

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


_FRAME = {
    "up": "x right, y up",
    "down": "x right, y down",
    "unset": "axis directions unspecified",
}
_CROSSING = "edges cross; no simple-loop orientation"
_UNKNOWN_AXES = "physical orientation unknown without axis directions"


def _records(rng):
    grid = list(product(range(2, 19), range(2, 15), (-2, 0, 1), _FRAME, (0, 1, 2)))
    rng.shuffle(grid)
    ids = rng.sample(range(0x10000, 0xFFFFF), len(grid))
    for code, (w, h, shear, frame, permutation) in zip(ids, grid, strict=True):
        points = ((0, 0), (w, 0), (w + shear, h), (shear, h + 1))
        order = ((0, 1, 2, 3), (0, 3, 2, 1), (0, 2, 1, 3))[permutation]
        yield f"G{code:x}", (frame, tuple(points[i] for i in order))


def _twice_area(points):
    return sum(
        x * v - u * y
        for (x, y), (u, v) in zip(points, (*points[1:], points[0]), strict=True)
    )


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _proper_crossing(a, b, c, d):
    # Fixture edges have four distinct endpoints and no collinear contacts.
    return (
        _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0
    )


def _describe(polygon):
    frame, points = _ROWS[polygon]
    a, b, c, d = points
    raw = _twice_area(points)
    if _proper_crossing(a, b, c, d) or _proper_crossing(b, c, d, a):
        return raw, _CROSSING, None
    if not raw:
        return raw, "zero area; no simple-loop orientation", None
    if frame == "unset":
        return raw, _UNKNOWN_AXES, None
    signed = -raw if frame == "down" else raw
    if signed > 0:
        return raw, "counterclockwise", "1,2,3,4"
    return raw, "clockwise", "1,4,3,2"


def _source(polygon):
    frame, points = _ROWS[polygon]
    return {
        "frame": _FRAME[frame],
        "vertices": " ".join(f"({x},{y})" for x, y in points),
    }


def _orientation(polygon):
    raw, orientation, _ = _describe(polygon)
    return {
        "frame": _FRAME[_ROWS[polygon][0]],
        "twice_signed_area": raw,
        "orientation": orientation,
    }


_rng = Random(54091)
_ROWS = dict(_records(_rng))
_ELIGIBLE = tuple(polygon for polygon in _ROWS if _describe(polygon)[2] is not None)
_DRAFTS = dict(
    zip(
        (f"d{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_ELIGIBLE))),
        _ELIGIBLE,
        strict=True,
    )
)
_BY_POLYGON = {polygon: draft for draft, polygon in _DRAFTS.items()}
_RECEIPTS = dict(
    zip(
        _DRAFTS,
        (f"e{n:x}" for n in _rng.sample(range(0x10000, 0xFFFFF), len(_DRAFTS))),
        strict=True,
    )
)
# Independent observed export index sequences. Faults reverse a derived copy only.
_EXPORTS = {}
for _draft, _polygon in _DRAFTS.items():
    _frame, _points = _ROWS[_polygon]
    _ccw = _twice_area(_points) * (-1 if _frame == "down" else 1) > 0
    if _rng.randrange(6) == 0:
        _ccw = not _ccw
    _EXPORTS[_RECEIPTS[_draft]] = "1,2,3,4" if _ccw else "1,4,3,2"


def _preview(polygon):
    raw, orientation, order = _describe(polygon)
    frame = _FRAME[_ROWS[polygon][0]]
    evidence = f"{frame}; raw double area {raw}; {orientation}."
    if order is None:
        return {"order": "not applicable", "proposal": evidence}
    return {
        "draft": _BY_POLYGON[polygon],
        "order": order,
        "proposal": f"{evidence} Proposed CCW order starts at source vertex 1.",
    }


def _export(draft):
    return {"receipt": _RECEIPTS[draft]}


def _audit(receipt, order):
    actual = _EXPORTS[receipt]
    return {
        "finding": f"Export index order matches: {actual}."
        if actual == order
        else f"Order mismatch: export has {actual}; expected {order}."
    }


def _cases(rng, count, *, mode="all"):
    if mode in ("all", "diagnosis"):
        population = tuple(_ROWS)
    elif mode in (_CROSSING, _UNKNOWN_AXES):
        population = tuple(
            polygon for polygon in _ROWS if _describe(polygon)[1] == mode
        )
    else:
        population = _ELIGIBLE
    if mode in ("diagnosis", "write"):
        population = tuple(
            {
                tuple(_orientation(polygon).values()): polygon for polygon in population
            }.values()
        )
    elif mode == "audit":
        population = tuple(
            {
                (_ROWS[polygon][1], _describe(polygon)[2]): polygon
                for polygon in population
            }.values()
        )
    for polygon in rng.sample(population, count):
        case = {"polygon": polygon}
        if mode == "audit":
            case.update(
                receipt=_RECEIPTS[_BY_POLYGON[polygon]],
                order=_describe(polygon)[2],
                vertices=_source(polygon)["vertices"],
            )
        yield case


_EXPORT_COPY = User(
    (
        "If {polygon} supports a well-defined CCW order, export that copy and verify the stored index sequence. Keep the source.",
        "For {polygon}, save a separate CCW copy only if the ring is simple and its axes are known; then check the export.",
        "Export and verify a CCW ordering of {polygon} if justified. Don't touch the original vertices.",
    )
)
_NO_EXPORT = (
    _EXPORT_COPY,
    Call("preview", polygon="{polygon}"),
    Assistant(("{result.proposal} No copy was exported.",)),
)


POLYGON = Parameter(("polygon", "ring_record"))
DRAFT = Parameter(("draft", "order_preview"))
RECEIPT = Parameter(("receipt", "export_receipt"))
ORDER = Parameter(("order", "expected_indices"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("source", _source),
        ("orientation", _orientation),
        ("preview", _preview),
        ("export", _export),
        ("audit", _audit),
    )
}

SCHEMA = Schema(
    "geometry_dataset_polygon_vertex_order",
    (
        Tool(
            "source",
            ("read_source_ring", "get_original_polygon"),
            (
                "Read original vertex sequence and frame.",
                "Fetch vertices in stored order, without interpretation.",
            ),
            (POLYGON,),
        ),
        Tool(
            "orientation",
            ("diagnose_ring_order", "check_polygon_orientation"),
            (
                "Compute signed area and diagnose ring orientation.",
                "Detect crossings and interpret order in the stated frame.",
            ),
            (POLYGON,),
        ),
        Tool(
            "preview",
            ("preview_ccw_copy", "draft_ring_reorder"),
            (
                "Propose CCW indices for a simple ring with known axes.",
                "Draft a separate CCW order; no source edits.",
            ),
            (POLYGON,),
        ),
        Tool(
            "export",
            ("export_ring_copy", "save_derived_ring"),
            (
                "Save an authorized order draft as a derived copy.",
                "Write only the copy and return its receipt.",
            ),
            (DRAFT,),
        ),
        Tool(
            "audit",
            ("verify_ring_export", "check_saved_vertex_order"),
            (
                "Compare saved source indices with the expected sequence.",
                "Read the export by receipt and check vertex order.",
            ),
            (RECEIPT, ORDER),
        ),
    ),
    (
        Task(
            "source_ring",
            (
                (
                    User(
                        (
                            "Show the original vertices and coordinate frame for {polygon}.",
                            "For {polygon}, read the untouched vertex sequence and axes, no diagnosis.",
                            "Get the stored ring for {polygon}, in original order with its frame.",
                        )
                    ),
                    Call("source", polygon="{polygon}"),
                    Assistant(("{result.vertices}; frame: {result.frame}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "order_diagnosis",
            (
                (
                    User(
                        (
                            "For {polygon}, give twice the signed shoelace area and say whether the ring has a meaningful orientation.",
                            "Does {polygon} run clockwise or counterclockwise? Check for self-crossing and include twice the raw signed area.",
                            "Diagnose {polygon}'s order using its actual axes, with the raw signed double area.",
                        )
                    ),
                    Call("orientation", polygon="{polygon}"),
                    Assistant(
                        (
                            "Raw twice-signed area: {result.twice_signed_area}. Frame: {result.frame}; {result.orientation}.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="diagnosis"),
        ),
        Task(
            "copy_preview",
            (
                (
                    User(
                        (
                            "Preview a counterclockwise copy for {polygon} if justified. Don't export anything.",
                            "What vertex index order would a CCW copy of {polygon} use? Preview only.",
                            "Draft a separate CCW ordering for {polygon}, but don't save it.",
                        )
                    ),
                    Call("preview", polygon="{polygon}"),
                    Assistant(
                        (
                            "{result.proposal} CCW indices: {result.order}. Nothing exported.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="diagnosis"),
        ),
        Task(
            "copy_export",
            (
                (
                    _EXPORT_COPY,
                    Call("preview", polygon="{polygon}", save_as="draft"),
                    Call("export", draft="{draft.draft}", save_as="saved"),
                    Call("audit", receipt="{saved.receipt}", order="{draft.order}"),
                    Assistant(
                        (
                            "Receipt {saved.receipt}. {result.finding} Source order unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task("copy_export_crossing", (_NO_EXPORT,), partial(_cases, mode=_CROSSING)),
        Task(
            "copy_export_unknown_axes",
            (_NO_EXPORT,),
            partial(_cases, mode=_UNKNOWN_AXES),
        ),
        Task(
            "copy_readback",
            (
                (
                    User(
                        (
                            "For source {vertices}, the copy should use indices {order}. Check export {receipt}; don't edit it.",
                            "Verify the saved sequence at {receipt} against {order} from source {vertices}.",
                            "Did export {receipt} use order {order} for the source ring {vertices}? Read only.",
                        )
                    ),
                    Call("audit", receipt="{receipt}", order="{order}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
