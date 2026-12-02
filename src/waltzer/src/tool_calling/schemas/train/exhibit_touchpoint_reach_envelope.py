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


def _drawing(control):
    rng = Random(f"touchpoint drawing:{control}")
    return (
        (rng.randint(2, 15), rng.randint(2, 15), rng.randint(75, 120)),
        rng.choice((90, 180, 270)),
        (rng.randint(-8, 8), rng.randint(18, 38), rng.randint(-8, 8)),
    )


def _csv(values):
    return ",".join(map(str, values))


def drawing(control):
    point, turn, origin = _drawing(control)
    return {"local_xyz": _csv(point), "ccw": turn, "visitor_offset": _csv(origin)}


def _position(control):
    (x, y, z), turn, (dx, dy, dz) = _drawing(control)
    a, b = {90: (-y, x), 180: (-x, -y), 270: (y, -x)}[turn]
    return a + dx, b + dy, z + dz


def project(control):
    return {"visitor_xyz": _csv(_position(control))}


def measure(control):
    (x, y, z), turn, origin = _drawing(control)
    # The mock-up crew reads three rulers attached to the visitor datum.
    directions = {90: (0, 1, -1, 0), 180: (-1, 0, 0, -1), 270: (0, -1, 1, 0)}
    ax, ay, bx, by = directions[turn]
    local = (x * ax + y * bx, x * ay + y * by, z)
    slip = Random(f"mock-up rulers:{control}").choice(
        ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 3, 0), (-2, 0, 4))
    )
    return {"ruler_xyz": _csv(v + d + s for v, d, s in zip(local, origin, slip))}


def check(point, envelope):
    x, y, z = map(int, point.split(","))
    width, depth, low, high = map(int, envelope.split(","))
    failures = [
        bound
        for bound, ok in (
            ("|X| max", abs(x) <= width),
            ("Y min", y >= 0),
            ("Y max", y <= depth),
            ("Z min", z >= low),
            ("Z max", z <= high),
        )
        if not ok
    ]
    return {"outside_bounds": ", ".join(failures) or "none"}


def _state(control, envelope):
    point = project(control)["visitor_xyz"]
    if check(point, envelope)["outside_bounds"] != "none":
        return "outside"
    return "matches" if measure(control)["ruler_xyz"] == point else "mismatch"


def stage(control, envelope):
    if _state(control, envelope) == "matches":
        return {"prototype_draft": control}
    return {"status": "not drafted"}


def cases(rng, count, state=None):
    for _ in range(count):
        while True:
            control = f"TP-{rng.getrandbits(28):07x}"
            envelope = _csv(
                (
                    rng.randint(9, 23),
                    rng.randint(20, 51),
                    rng.randint(75, 90),
                    rng.randint(104, 127),
                )
            )
            if state is None or _state(control, envelope) == state:
                break
        point = _csv((rng.randint(-25, 25), rng.randint(-4, 55), rng.randint(70, 130)))
        yield {"control": control, "envelope": envelope, "point": point}


KEY = (Parameter(("control", "mockup_ref")),)
LIMITS = Parameter(("envelope", "bounds"))
ORDER = " Limits in cm (max |X|, max forward Y from 0, min Z, max Z): {envelope}."
PROJECT = Call("project", save_as="design", control="{control}")
CHECK = Call(
    "check", save_as="fit", point="{design.visitor_xyz}", envelope="{envelope}"
)
MEASURE = Call("measure", save_as="rulers", control="{control}")
DRAFT = User(
    (
        "Draft {control} only if it meets my prototype reach limits and rulers match the design."
        + ORDER,
        "For {control}, draft only if the visitor coordinates pass my limits and agree with the mock-up."
        + ORDER,
        "Stage a layout draft for {control} if its projected point fits every supplied bound and agrees with the ruler reading."
        + ORDER,
    )
)

SCHEMA = Schema(
    "exhibit_touchpoint_reach_envelope",
    (
        Tool(
            "drawing",
            ("touchpoint_drawing", "read_control_frame"),
            (
                "Read local XYZ, plan rotation and datum offset in cm.",
                "Get the drawing control and its visitor-frame transform.",
            ),
            KEY,
        ),
        Tool(
            "project",
            ("visitor_coordinates", "transform_control"),
            (
                "Transform the drawing point into visitor XYZ in cm.",
                "Compute reach coordinates from the design, not the mock-up.",
            ),
            KEY,
        ),
        Tool(
            "measure",
            ("read_mockup_rulers", "measure_touchpoint"),
            (
                "Read independently observed visitor XYZ in cm.",
                "Look up the mock-up ruler readings in visitor space.",
            ),
            KEY,
        ),
        Tool(
            "check",
            ("test_reach_bounds", "check_design_envelope"),
            (
                "Test visitor XYZ against |X| max, Y in [0,max], and Z in [min,max].",
                "List failed prototype bounds: |X| max, Y min or max, Z min or max.",
            ),
            (Parameter(("point", "visitor_xyz")), LIMITS),
        ),
        Tool(
            "stage",
            ("draft_touchpoint", "stage_control_layout"),
            (
                "Stage a prototype draft only if bounds pass and rulers agree.",
                "Save a verified mock layout, not a compliance decision.",
            ),
            (*KEY, LIMITS),
        ),
    ),
    (
        Task(
            "source_drawing",
            (
                (
                    User(
                        (
                            "Get the drawing control and visitor datum for {control}.",
                            "What's the local XYZ and transform for {control}?",
                            "Read the source placement of {control}, before transforming it.",
                        )
                    ),
                    Call("drawing", control="{control}"),
                    Assistant(
                        (
                            "Local XYZ: {result.local_xyz} cm. Turn {result.ccw}° CCW in XY, then add XYZ "
                            "offset {result.visitor_offset} cm.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "ruler_reading",
            (
                (
                    User(
                        (
                            "Read the physical mock-up coordinates for {control}.",
                            "What XYZ did the rulers give for {control}?",
                            "Give me the observed visitor-space point for {control}, not the drawing.",
                        )
                    ),
                    MEASURE,
                    Assistant(("Mock-up ruler XYZ: {rulers.ruler_xyz} cm.",)),
                ),
            ),
            cases,
        ),
        Task(
            "supplied_point",
            (
                (
                    User(
                        (
                            "Test visitor XYZ {point} cm against this design envelope."
                            + ORDER,
                            "At visitor XYZ {point} cm, which of my limits fail?"
                            + ORDER,
                            "Check all of these mock-up constraints using visitor XYZ {point} cm."
                            + ORDER,
                        )
                    ),
                    Call("check", point="{point}", envelope="{envelope}"),
                    Assistant(
                        (
                            "Outside bounds: {result.outside_bounds}. This is a prototype check, not certification.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "check_design",
            (
                (
                    User(
                        (
                            "Test {control} against my design limits; no draft."
                            + ORDER,
                            "Compute visitor XYZ for {control} and tell me which constraints fail."
                            + ORDER,
                            "Review {control} for fit in this prototype envelope from the drawing only."
                            + ORDER,
                        )
                    ),
                    PROJECT,
                    CHECK,
                    Assistant(
                        (
                            "Design XYZ: {design.visitor_xyz} cm. Outside bounds: {fit.outside_bounds}. Nothing drafted.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "missing_envelope",
            (
                (
                    User(
                        (
                            "Stage {control} if it's within reach.",
                            "Draft the touchpoint for {control} if it fits the reach envelope.",
                            "Can you stage a layout for {control} if the reach is okay?",
                        )
                    ),
                    PROJECT,
                    Assistant(
                        (
                            "Design XYZ: {design.visitor_xyz} cm. What lateral, forward and height limits should I apply? Nothing drafted.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "verified_draft",
            (
                (
                    DRAFT,
                    PROJECT,
                    CHECK,
                    MEASURE,
                    Call("stage", control="{control}", envelope="{envelope}"),
                    Assistant(
                        (
                            "Design and rulers agree at {design.visitor_xyz} cm; all bounds pass. Prototype draft: {result.prototype_draft}.",
                        )
                    ),
                ),
            ),
            partial(cases, state="matches"),
        ),
        Task(
            "out_of_reach",
            (
                (
                    DRAFT,
                    PROJECT,
                    CHECK,
                    Assistant(
                        (
                            "Design XYZ: {design.visitor_xyz} cm. Outside bounds: {fit.outside_bounds}. Nothing drafted.",
                        )
                    ),
                ),
            ),
            partial(cases, state="outside"),
        ),
        Task(
            "mockup_disagrees",
            (
                (
                    DRAFT,
                    PROJECT,
                    CHECK,
                    MEASURE,
                    Assistant(
                        (
                            "Design XYZ {design.visitor_xyz} cm passes, but the rulers read {rulers.ruler_xyz} cm. Nothing drafted.",
                        )
                    ),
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
        ("project", project),
        ("measure", measure),
        ("check", check),
        ("stage", stage),
    )
}
