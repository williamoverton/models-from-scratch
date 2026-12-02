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


def _panel(panel):
    rng = Random(f"panel geometry:{panel}")
    return tuple(rng.randint(lo, hi) for lo, hi in ((0, 5), (1, 5), (14, 24), (9, 18)))


def _frame(panel):
    rng = Random(f"bay drawing:{panel}")
    return (
        rng.choice((90, 270)),
        rng.randint(18, 30),
        rng.randint(15, 30),
        rng.randint(34, 48),
        rng.randint(40, 58),
        rng.randint(2, 6),
    )


def drawing(panel):
    x, y, w, h = _panel(panel)
    return {"rectangle": f"({x},{y}) to ({x + w},{y + h}) cm"}


def frame(panel):
    angle, tx, ty, w, h, gap = _frame(panel)
    return {
        "ccw": angle,
        "drawing_origin": f"({tx},{ty}) cm",
        "bay_bounds": f"(0,0) to ({w},{h}) cm",
        "required_cm": gap,
    }


def _nominal(panel):
    x, y, w, h = _panel(panel)
    angle, tx, ty, bw, bh, gap = _frame(panel)
    points = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    corners = (
        [(tx - b, ty + a) for a, b in points]
        if angle == 90
        else [(tx + b, ty - a) for a, b in points]
    )
    xs, ys = zip(*corners)
    return corners, min(min(xs), bw - max(xs), min(ys), bh - max(ys)), gap


def projection(panel):
    corners, nearest, gap = _nominal(panel)
    return {
        "corners_cm": " ".join(f"({x},{y})" for x, y in corners),
        "nearest_cm": nearest,
        "required_cm": gap,
    }


def survey(panel):
    x, y, w, h = _panel(panel)
    angle, tx, ty, bw, bh, _ = _frame(panel)
    rng = Random(f"tape survey:{panel}")
    shift_x, shift_y = rng.choice(((0, 0), (0, 0), (0, 0), (-3, 0), (1, 4), (0, -2)))
    # The mocked tape crew measures the dry-fit footprint against the bay edges.
    left, bottom = (tx - y - h, ty + x) if angle == 90 else (tx + y, ty - x - w)
    left += shift_x
    bottom += shift_y
    return {"nearest_cm": min(left, bw - left - h, bottom, bh - bottom - w)}


def _state(panel):
    _, nearest, gap = _nominal(panel)
    measured = survey(panel)["nearest_cm"]
    if nearest != measured:
        return "mismatch"
    return "fits" if nearest >= gap else "tight"


def stage(panel):
    return (
        {"layout_draft": panel} if _state(panel) == "fits" else {"status": "not staged"}
    )


def cases(rng, count, state=None):
    for _ in range(count):
        while True:
            panel = f"EP-{rng.getrandbits(28):07x}"
            if state is None or _state(panel) == state:
                break
        yield {"panel": panel}


KEY = (Parameter(("panel", "layout_ref")),)
PROJECT = Call("projection", save_as="plan", panel="{panel}")
SURVEY = Call("survey", save_as="tape", panel="{panel}")
PLACE = User(
    (
        "Stage {panel} if the bay projection and tape survey agree and clearance meets the brief.",
        "For {panel}, draft the layout only after matching the measured gap to the bay projection and confirming it fits.",
        "Check design and tape clearance on {panel}; stage it only if they match and clear the requirement.",
    )
)
COMPARE = "Plan: {plan.nearest_cm} cm; tape: {tape.nearest_cm} cm; required: {plan.required_cm} cm."

SCHEMA = Schema(
    "exhibit_panel_rotation_coordinates",
    (
        Tool(
            "drawing",
            ("read_panel_outline", "panel_drawing"),
            (
                "Read the source rectangle in drawing coordinates.",
                "Get the original drawing footprint.",
            ),
            KEY,
        ),
        Tool(
            "frame",
            ("read_bay_frame", "bay_datum"),
            (
                "Read bay bounds, rotation, origin and required gap.",
                "Get the drawing-to-bay frame specification.",
            ),
            KEY,
        ),
        Tool(
            "projection",
            ("project_panel", "bay_projection"),
            (
                "Compute bay-space corners and signed clearance from drawings.",
                "Rotate the drawing into the bay and calculate its nearest gap.",
            ),
            KEY,
        ),
        Tool(
            "survey",
            ("read_tape_survey", "dry_fit_gap"),
            (
                "Read the independent dry-fit tape gap.",
                "Look up measured clearance, not design clearance.",
            ),
            KEY,
        ),
        Tool(
            "stage",
            ("stage_panel_layout", "draft_exhibit_layout"),
            (
                "Stage a layout after design and tape clearance agree and pass.",
                "Write a panel layout draft once its bay fit is confirmed.",
            ),
            KEY,
        ),
    ),
    (
        Task(
            "drawing",
            (
                (
                    User(
                        (
                            "Read the drawing-frame outline of {panel}.",
                            "What's the source rectangle for {panel}, before rotation?",
                            "I need the original drawing footprint of {panel}.",
                        )
                    ),
                    Call("drawing", panel="{panel}"),
                    Assistant(("Drawing: {result.rectangle}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "frame",
            (
                (
                    User(
                        (
                            "What's the bay transform and clearance rule for {panel}?",
                            "Read the bay datum and bounds for {panel}.",
                            "Give me the frame specification for {panel}, not its projected corners.",
                        )
                    ),
                    Call("frame", panel="{panel}"),
                    Assistant(
                        (
                            "Turn {result.ccw}° CCW about the drawing origin, then translate to {result.drawing_origin}. "
                            "Bay: {result.bay_bounds}; gap: {result.required_cm} cm minimum.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "survey",
            (
                (
                    User(
                        (
                            "What gap did the tape crew actually measure for {panel}?",
                            "Read the dry-fit clearance for {panel}.",
                            "Give me the observed gap for {panel}, not the drawing estimate.",
                        )
                    ),
                    SURVEY,
                    Assistant(("Tape clearance: {tape.nearest_cm} cm.",)),
                ),
            ),
            cases,
        ),
        Task(
            "projection_only",
            (
                (
                    User(
                        (
                            "Show the bay-space corners and gap of {panel}; don't stage anything.",
                            "I need the rotated corners and design gap for {panel}, for review only.",
                            "Where does {panel} land in the bay, and what clearance is predicted?",
                        )
                    ),
                    PROJECT,
                    Assistant(
                        (
                            "Bay corners (cm): {plan.corners_cm}. Gap: {plan.nearest_cm} cm; "
                            "required: {plan.required_cm} cm. Nothing staged.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "confirmed_fit",
            (
                (
                    PLACE,
                    PROJECT,
                    SURVEY,
                    Call("stage", panel="{panel}"),
                    Assistant((COMPARE + " Layout {result.layout_draft} staged.",)),
                ),
            ),
            partial(cases, state="fits"),
        ),
        Task(
            "insufficient_gap",
            (
                (
                    PLACE,
                    PROJECT,
                    SURVEY,
                    Assistant((COMPARE + " The gap is too small; nothing staged.",)),
                ),
            ),
            partial(cases, state="tight"),
        ),
        Task(
            "survey_disagrees",
            (
                (
                    PLACE,
                    PROJECT,
                    SURVEY,
                    Assistant((COMPARE + " The readings disagree; nothing staged.",)),
                ),
            ),
            partial(cases, state="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("drawing", drawing),
        ("frame", frame),
        ("projection", projection),
        ("survey", survey),
        ("stage", stage),
    )
}
