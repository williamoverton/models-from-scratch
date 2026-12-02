"""Compare already-filed cut regions without altering records or fabric."""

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


def _translate(rect, offset):
    x, y, width, height = rect
    dx, dy = offset
    return x + dx, y + dy, width, height


def _records():
    rng = Random(94091)
    rows = {}
    for code in rng.sample(range(0x10000, 0xFFFFF), 640):
        x, y = rng.randrange(60, 160), rng.randrange(60, 160)
        w, h = rng.randrange(7, 24), rng.randrange(7, 24)
        right_x = x + rng.choice((w - 1, w // 2, -2, w, w + 1, w + 5))
        right_y = y + rng.choice((0, 1, h + 2, h, -2))
        a = x, y, w, h
        b = right_x, right_y, rng.randrange(7, 24), rng.randrange(7, 24)
        parents = rng.sample(("Lark", "Dune", "Alder", "Tern", "Brook", "Flax"), 2)
        off_a = rng.randrange(50), rng.randrange(50)
        off_b = rng.randrange(50), rng.randrange(50)
        local_a = _translate(a, (-off_a[0], -off_a[1]))
        local_b = _translate(b, (-off_b[0], -off_b[1]))
        mode = rng.randrange(8)
        basis_a = (parents[0], off_a) if mode != 0 else None
        parent_b = parents[1] if mode == 1 else parents[0]
        basis_b = (parent_b, off_b) if mode != 2 else None
        # A separate intake sketch is digitized into its own parent coordinates.
        sketch_b = (
            _translate(b, (rng.choice((-12, -5, 8, 20)), 0))
            if rng.randrange(3) == 0
            else b
        )
        sketch = (a, sketch_b) if rng.randrange(5) != 0 else None
        rows[f"C{code:x}"] = (local_a, local_b, basis_a, basis_b, sketch)
    return rows


_ROWS = _records()


def _rect(rect):
    x, y, width, height = rect
    return f"({x},{y}) {width}×{height} mm"


def _claims(pair):
    a, b, _, _, _ = _ROWS[pair]
    return f"Filed local rectangles (lower-left plus size): A {_rect(a)}; B {_rect(b)}."


def _basis(pair):
    def frame(value):
        if value is None:
            return "parent offset unrecorded"
        parent, (x, y) = value
        return f"parent {parent}, origin ({x},{y}) mm"

    _, _, a, b, _ = _ROWS[pair]
    return f"A: {frame(a)}; B: {frame(b)}. Recorded axes are aligned to the parent."


def _classify(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    if width > 0 and height > 0:
        return "overlap", f"Positive-area conflict: {width * height} mm²."
    if width >= 0 and height >= 0:
        return "disjoint", "Boundary contact only; no positive-area conflict."
    return "disjoint", "Separated; no shared area."


def _compare(pair):
    a, b, frame_a, frame_b, _ = _ROWS[pair]
    if frame_a is None or frame_b is None:
        return {
            "status": "unknown",
            "detail": "A parent offset is missing; local rectangles cannot be compared.",
        }
    if frame_a[0] != frame_b[0]:
        return {
            "status": "unknown",
            "detail": "Different parent labels with no common-frame link; overlap is undetermined.",
        }
    a, b = _translate(a, frame_a[1]), _translate(b, frame_b[1])
    status, detail = _classify(a, b)
    return {
        "status": status,
        "detail": f"On {frame_a[0]}: A {_rect(a)}; B {_rect(b)}. {detail}",
    }


def _sketch(pair):
    sketch = _ROWS[pair][4]
    if sketch is None:
        return "No independent intake sketch with registered parent coordinates."
    a, b = sketch
    return f"Intake sketch, common parent frame: A {_rect(a)}; B {_rect(b)}."


def _verify(pair, status):
    sketch = _ROWS[pair][4]
    if sketch is None:
        return "No registered intake sketch for independent comparison."
    observed, detail = _classify(*sketch)
    if status == "unknown":
        return f"The independent sketch shows {observed}, but does not supply the missing link for the filed claims. {detail}"
    finding = (
        "agrees" if status == observed else f"disagrees with the filing ({status})"
    )
    return f"The independent sketch shows {observed} and {finding}. {detail}"


def _cases(rng, count):
    for pair in rng.sample(tuple(_ROWS), count):
        yield {"pair": pair}


PAIR = Parameter(("pair", "filing_ref"))
STATUS = Parameter(("status", "filed_relation"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("claims", _claims),
        ("basis", _basis),
        ("compare", _compare),
        ("sketch", _sketch),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "fabric_swatch_shared_cut_origin",
    (
        Tool(
            "claims",
            ("read_filed_cut_rectangles", "get_local_cut_claims"),
            (
                "Read the recorded local rectangles.",
                "List local corners and sizes without transforming them.",
            ),
            (PAIR,),
        ),
        Tool(
            "basis",
            ("read_parent_frame_links", "inspect_cut_origin_offsets"),
            (
                "Read parent origin links and offsets.",
                "Fetch the filed references for registering rectangles.",
            ),
            (PAIR,),
        ),
        Tool(
            "compare",
            ("compare_filed_cut_regions", "check_shared_cut_origin"),
            (
                "Compare filed rectangles in a supported common frame.",
                "Classify overlap, separation, or an unknown basis.",
            ),
            (PAIR,),
        ),
        Tool(
            "sketch",
            ("read_intake_cut_sketch", "lookup_independent_rectangles"),
            (
                "Read an independent registered intake sketch.",
                "Get sketch coordinates without assessing the filing.",
            ),
            (PAIR,),
        ),
        Tool(
            "verify",
            ("check_cut_filing_against_sketch", "verify_cut_region_relation"),
            (
                "Compare a filed relation with independently sketched regions.",
                "Check a proposed overlap relation against intake evidence.",
            ),
            (PAIR, STATUS),
        ),
    ),
    (
        Task(
            "local_claims",
            (
                (
                    User(
                        (
                            "Read the filed local rectangles for {pair}; don't align or compare them.",
                            "For {pair}, give me the two original corners and sizes.",
                            "Show the local boxes as submitted on {pair}, not their parent positions.",
                        )
                    ),
                    Call("claims", pair="{pair}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "origin_evidence",
            (
                (
                    User(
                        (
                            "Read the parent origin links for {pair}. Any missing offsets?",
                            "Where do the local frames of {pair} start on the parent?",
                            "For {pair}, inspect only the filed basis for putting the boxes in one frame.",
                        )
                    ),
                    Call("basis", pair="{pair}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_overlap",
            (
                (
                    User(
                        (
                            "Do the filed regions for {pair} overlap in a documented common parent frame?",
                            "Compare the two existing rectangles under {pair}; say if it's a conflict, compatible, or unsupported.",
                            "For {pair}, determine whether the boxes share positive area, but only when their frame is known.",
                        )
                    ),
                    Call("compare", pair="{pair}"),
                    Assistant(("{result.detail}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "sketch_coordinates",
            (
                (
                    User(
                        (
                            "Read just the independent intake sketch for {pair}.",
                            "Show the registered sketch rectangles for {pair}, not what was filed.",
                            "What's on the separate intake drawing for {pair}? Don't compare it yet.",
                        )
                    ),
                    Call("sketch", pair="{pair}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_filed_relation",
            (
                (
                    User(
                        (
                            "Compare the filed cut regions for {pair}, then check the conclusion against the independent sketch.",
                            "For {pair}, cross-check the filing's overlap finding with the intake drawing; don't change either.",
                            "Work out if the filed boxes of {pair} share area, and verify the finding with the separately recorded sketch.",
                        )
                    ),
                    Call("compare", pair="{pair}", save_as="filed"),
                    Call("verify", pair="{pair}", status="{filed.status}"),
                    Assistant(("Filing: {filed.detail} {result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "unregistered_overlay",
            (
                (
                    User(
                        (
                            "A local-coordinate overlay makes {pair} look like a conflict. Check whether the origin notes support that overlay before I flag it.",
                            "Before flagging {pair} from its raw local positions, check the filed parent links. Don't compare areas yet.",
                            "Can I take raw local coordinates for {pair} to be in one frame? Inspect the basis only; leave the filing alone.",
                        )
                    ),
                    Call("basis", pair="{pair}"),
                    Assistant(
                        (
                            "{result} Don't flag a conflict from raw local positions; use a supported common frame first. No filing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
