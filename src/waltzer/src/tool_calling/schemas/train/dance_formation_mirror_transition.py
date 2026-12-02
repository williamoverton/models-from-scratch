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


AXIS_NOTES = {
    "mirror": "Reverse the sign: positive mirror x is stage left.",
    "stage": "Keep the sign: positive stage x is stage right.",
}
VIEWS = tuple(AXIS_NOTES)


def signed_position(rng, maximum=16):
    return f"{rng.randint(1, maximum) * rng.choice((-1, 1)):+d}"


def chart_fixture(dance):
    rng = Random(f"formation chart:{dance}")
    return rng.choice((*VIEWS, "unlabeled")), signed_position(rng), rng.randint(2, 8)


def cue_window(cue):
    rng = Random(f"cue sheet:{cue}")
    leave = rng.randint(1, 24)
    return leave, leave + rng.randint(1, 10)


def confirmed_view(dance):
    return Random(f"original chart frame:{dance}").choice(VIEWS)


def chart(dance):
    frame, x, span = chart_fixture(dance)
    return {"view": frame, "x": x, "min_intervals": span}


def timing(cue):
    leave, land = cue_window(cue)
    return {"leave": str(leave), "land": str(land), "intervals": land - leave}


def stage_x(view, x):
    return f"{-int(x) if view == 'mirror' else int(x):+d}"


def draft(dance, view, x, cue):
    start, end = cue_window(cue)
    frame, mark, span = chart_fixture(dance)
    if (
        view not in AXIS_NOTES
        or frame not in (view, "unlabeled")
        or x != mark
        or end - start < span
    ):
        return "No rehearsal draft made."
    return f"{dance}: leave on {start}; land at stage x {stage_x(view, x)} on {end}."


def observe(dance, cue):
    rng = Random(f"floor log:{dance}:{cue}")
    recorded_view, x, _ = chart_fixture(dance)
    view = confirmed_view(dance) if recorded_view == "unlabeled" else recorded_view
    _, land = cue_window(cue)
    shift_x, shift_count = rng.choice(((0, 0), (0, 0), (1, 0), (0, 1), (-2, -1)))
    return {
        "stage_x": f"{int(stage_x(view, x)) + shift_x:+d}",
        "landed_on": land + shift_count,
    }


def axis(view):
    return AXIS_NOTES[view]


def cases(rng, count, *, labeled=None, fits=None):
    for _ in range(count):
        while True:
            dance = f"F-{rng.randrange(1000000, 10000000)}"
            cue = f"Q-{rng.randrange(1000000, 10000000)}"
            frame, x, span = chart_fixture(dance)
            leave, land = cue_window(cue)
            if (labeled is None or labeled == (frame != "unlabeled")) and (
                fits is None or fits == (land - leave >= span)
            ):
                break
        view = confirmed_view(dance) if frame == "unlabeled" else frame
        expected = stage_x(view, x)
        observation = observe(dance, cue)
        matches = observation == {"stage_x": expected, "landed_on": land}
        yield {
            "dance": dance,
            "cue": cue,
            "view": view,
            "expected": expected,
            "match": "match" if matches else "differ",
        }


def fits_cases(rng, count):
    return cases(rng, count, labeled=True, fits=True)


def short_cases(rng, count):
    return cases(rng, count, labeled=True, fits=False)


def unlabeled_cases(rng, count):
    return cases(rng, count, labeled=False)


def clarified_cases(rng, count):
    return cases(rng, count, labeled=False, fits=True)


def clarified_short_cases(rng, count):
    return cases(rng, count, labeled=False, fits=False)


def conversion_cases(rng, count):
    for _ in range(count):
        view = rng.choice(VIEWS)
        x = signed_position(rng, maximum=120)
        yield {"view": view, "x": x, "converted": stage_x(view, x)}


DRAFT_REQUEST = User(
    (
        "Draft {dance} for the {cue} cue only if its chart viewpoint is clear and the move fits the counts. Use stage coordinates.",
        "I need a stage-coordinate transition draft for {dance} on {cue}. Don't draft if the viewpoint is missing or the cue is too short.",
        "Use the chart and {cue} window for {dance}. Make a rehearsal draft only with a known view and enough counts.",
    )
)
READ_CHART = Call("chart", save_as="diagram", dance="{dance}")
READ_TIMING = Call("timing", save_as="window", cue="{cue}")
ASK_VIEW = Assistant(
    (
        "{dance}'s diagram is unlabeled. Is it mirror or stage view? I haven't drafted it.",
    )
)
CONFIRM_VIEW = User(
    (
        "It's {view} view. Go ahead if the cue allows enough counts.",
        "I checked: the chart is in {view} view. Please draft it if the timing fits.",
        "Use {view} as the chart viewpoint. Draft only if the cue window is long enough.",
    )
)
HOLD_COUNTS = Assistant(
    (
        "{cue} allows {window.intervals} count intervals, but {dance} needs {diagram.min_intervals}. No draft made.",
    )
)

SCHEMA = Schema(
    id="dance_formation_mirror_transition",
    tools=(
        Tool(
            "chart",
            ("formation_diagram", "read_transition_chart"),
            (
                "Read chart viewpoint, target x and required count intervals.",
                "Get the diagram's frame, lateral target and minimum move span.",
            ),
            (Parameter(("dance", "transition")),),
        ),
        Tool(
            "timing",
            ("movement_cue_window", "read_cue_counts"),
            (
                "Read a cue's release and landing counts.",
                "Look up the permitted movement window for a cue.",
            ),
            (Parameter(("cue", "cue_name")),),
        ),
        Tool(
            "draft",
            ("draft_stage_transition", "make_rehearsal_draft"),
            (
                "Draft from a confirmed view and cue; mirror x is reversed.",
                "Draft a timed stage move: negate mirror x, keep stage x.",
            ),
            (
                Parameter(("dance", "transition")),
                Parameter(("view", "chart_frame")),
                Parameter(("x", "diagram_x")),
                Parameter(("cue", "cue_name")),
            ),
        ),
        Tool(
            "observe",
            ("floor_captain_landing", "read_landing_log"),
            (
                "Read the floor captain's observed stage x and landing count.",
                "Get the actual landing from the rehearsal log.",
            ),
            (Parameter(("dance", "transition")), Parameter(("cue", "cue_name"))),
        ),
        Tool(
            "axis",
            ("stage_axis_convention", "lookup_view_conversion"),
            (
                "Read how a named chart viewpoint maps to stage x.",
                "Get the lateral sign convention for mirror or stage charts.",
            ),
            (Parameter(("view", "chart_frame")),),
        ),
    ),
    tasks=(
        Task(
            "draft_feasible",
            (
                (
                    DRAFT_REQUEST,
                    READ_CHART,
                    READ_TIMING,
                    Call(
                        "draft",
                        dance="{dance}",
                        view="{diagram.view}",
                        x="{diagram.x}",
                        cue="{cue}",
                    ),
                    Assistant(("Rehearsal draft — {result}",)),
                ),
            ),
            fits_cases,
        ),
        Task(
            "hold_for_viewpoint",
            (
                (
                    DRAFT_REQUEST,
                    READ_CHART,
                    ASK_VIEW,
                ),
            ),
            unlabeled_cases,
        ),
        Task(
            "draft_after_view_confirmation",
            (
                (
                    DRAFT_REQUEST,
                    READ_CHART,
                    ASK_VIEW,
                    CONFIRM_VIEW,
                    READ_TIMING,
                    Call(
                        "draft",
                        dance="{dance}",
                        view="{view}",
                        x="{diagram.x}",
                        cue="{cue}",
                    ),
                    Assistant(("Rehearsal draft — {result}",)),
                ),
            ),
            clarified_cases,
        ),
        Task(
            "hold_for_counts_after_view_confirmation",
            (
                (
                    DRAFT_REQUEST,
                    READ_CHART,
                    ASK_VIEW,
                    CONFIRM_VIEW,
                    READ_TIMING,
                    HOLD_COUNTS,
                ),
            ),
            clarified_short_cases,
        ),
        Task(
            "hold_for_counts",
            (
                (
                    DRAFT_REQUEST,
                    READ_CHART,
                    READ_TIMING,
                    HOLD_COUNTS,
                ),
            ),
            short_cases,
        ),
        Task(
            "cue_only",
            (
                (
                    User(
                        (
                            "When can we leave and when must we land on {cue} for {dance}? No draft.",
                            "For the {cue} cue during {dance}, I just need the release and landing counts.",
                            "Read {cue}'s movement window before we rehearse {dance}. Don't plan positions.",
                        )
                    ),
                    READ_TIMING,
                    Assistant(
                        ("Leave on count {window.leave}; land on count {window.land}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "view_conversion_only",
            (
                (
                    User(
                        (
                            "For x {x} on a {view} chart, what's the conversion rule and the resulting stage x?",
                            "In a {view} diagram the mark is x {x}. What is that in stage coordinates?",
                            "Read the x-axis rule for the {view} viewpoint and apply it to {x}. No draft.",
                        )
                    ),
                    Call("axis", view="{view}"),
                    Assistant(("{result} Chart x {x} is stage x {converted}.",)),
                ),
            ),
            conversion_cases,
        ),
        Task(
            "recorded_landing",
            (
                (
                    User(
                        (
                            "Where and on what count did {dance} actually land at {cue}? Use the rehearsal log.",
                            "Read the floor captain's observed stage x and count for {dance} on {cue}.",
                            "I need the recorded landing for the {cue} run of {dance}, not the planned mark.",
                        )
                    ),
                    Call("observe", dance="{dance}", cue="{cue}"),
                    Assistant(
                        (
                            "The captain logged stage x {result.stage_x} on count {result.landed_on}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "audit_landing",
            (
                (
                    User(
                        (
                            "For the feasible {cue} run of {dance}, did actual stage x and landing count both match the plan? Check the chart, cue sheet and floor log.",
                            "Compare {dance}'s recorded landing on {cue} with its labeled formation and cue counts. Don't make a new draft.",
                            "Audit the {cue} landing for {dance}: planned stage x and count versus the floor captain's record.",
                        )
                    ),
                    READ_CHART,
                    READ_TIMING,
                    Call("observe", dance="{dance}", cue="{cue}"),
                    Assistant(
                        (
                            "Planned: stage x {expected}, count {window.land}. Logged: stage x {result.stage_x}, count {result.landed_on}. They {match}.",
                        )
                    ),
                ),
            ),
            fits_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "chart": (direct_case, chart),
    "timing": (direct_case, timing),
    "draft": (direct_case, draft),
    "observe": (direct_case, observe),
    "axis": (direct_case, axis),
}
