"""Resolve named masters or explicit coordinates for a destination-safe export."""

from dataclasses import dataclass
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


VARIABLE = "variable source"
STATIC = "labeled static approximation"
BLOCKED = "no supported export"


@dataclass(frozen=True)
class Job:
    instance: str
    named_axes: tuple[int, int]
    weights: tuple[int, int]
    widths: tuple[int, int]
    route: str
    approved_axes: tuple[int, int]
    approved_mode: str
    captured_axes: tuple[int, int]
    captured_variable: bool
    captured_label: bool


def _fixtures():
    rng = Random(40129)
    rows = {}
    for number in rng.sample(range(10000, 99999), 480):
        weights = rng.choice(((100, 800), (200, 900), (300, 700)))
        widths = rng.choice(((70, 125), (85, 110), (90, 130)))
        named = (rng.randrange(weights[0], weights[1] + 1, 25), rng.randint(*widths))
        approved = rng.choice((named, (rng.randint(*weights), rng.randint(*widths))))
        mode = rng.choice((VARIABLE, STATIC))
        observed = rng.choice(
            (approved, approved, (rng.randint(*weights), rng.randint(*widths)))
        )
        variable = rng.choice(
            (mode == VARIABLE, mode == VARIABLE, rng.choice((True, False)))
        )
        rows[f"V{number}"] = Job(
            rng.choice(("Reading", "Deck", "Poster", "Wayfinding")),
            named,
            weights,
            widths,
            rng.choice((VARIABLE, VARIABLE, STATIC, BLOCKED)),
            approved,
            mode,
            observed,
            variable,
            rng.choice((True, True, False)),
        )
    return rows


JOBS = _fixtures()


def _axes(coords):
    return f"wght={coords[0]},wdth={coords[1]}"


def named(job, name):
    row = JOBS[job]
    if name != row.instance:
        raise ValueError("unknown instance in this job")
    return {"axes": _axes(row.named_axes)}


def limits(job):
    row = JOBS[job]
    return {
        "wght": f"{row.weights[0]}–{row.weights[1]}",
        "wdth": f"{row.widths[0]}–{row.widths[1]}",
    }


def destination(job):
    mode = JOBS[job].route
    return {
        "mode": mode,
        "detail": {
            VARIABLE: "accepts editable variations",
            STATIC: "accepts only static output",
            BLOCKED: "accepts neither variable nor static font output",
        }[mode],
    }


def export(job, axes, mode):
    row = JOBS[job]
    weight, width = (int(axis.split("=")[1]) for axis in axes.split(","))
    if (
        mode == BLOCKED
        or mode != row.route
        or axes != _axes((weight, width))
        or not row.weights[0] <= weight <= row.weights[1]
        or not row.widths[0] <= width <= row.widths[1]
    ):
        raise ValueError("unsupported export route or coordinates")
    return {"artifact": f"{job}.{'vf' if mode == VARIABLE else 'static'}", "mode": mode}


def audit(job):
    row = JOBS[job]
    issues = []
    if row.captured_axes != row.approved_axes:
        issues.append(
            f"approved {_axes(row.approved_axes)}, captured {_axes(row.captured_axes)}"
        )
    if row.captured_variable != (row.approved_mode == VARIABLE):
        issues.append(
            f"approved {row.approved_mode}, captured {'variable' if row.captured_variable else 'static'}"
        )
    if (
        row.approved_mode == STATIC
        and not row.captured_variable
        and not row.captured_label
    ):
        issues.append("static approximation is unlabeled")
    return {
        "finding": "; ".join(issues)
        if issues
        else f"matches {_axes(row.approved_axes)} as {row.approved_mode}"
    }


def cases(rng, count, *, routes=None, outside=False):
    keys = [key for key, row in JOBS.items() if routes is None or row.route in routes]
    for job in rng.choices(keys, k=count):
        row = JOBS[job]
        weight, width = rng.randint(*row.weights), rng.randint(*row.widths)
        if outside:
            if rng.choice((True, False)):
                weight = rng.choice((row.weights[0] - 25, row.weights[1] + 25))
            else:
                width = rng.choice((row.widths[0] - 5, row.widths[1] + 5))
        yield {"job": job, "name": row.instance, "axes": _axes((weight, width))}


JOB = Parameter(("job", "font_job"))
NAME = Parameter(("name", "instance_name"))
NAMED = Call("named", save_as="instance", job="{job}", name="{name}")
DESTINATION = Call("destination", save_as="target", job="{job}")
NAMED_REQUEST = User(
    (
        "Export {name} for {job}. Keep it variable if accepted; otherwise a labeled static approximation is okay if supported.",
        "Prepare {job} at the named {name} coordinates. Preserve the variable source whenever possible; only flatten to a labeled approximation if the target requires it.",
        "Send {name} to the local export for {job}, keeping editable axes if supported. If restricted to static, label it an approximation; otherwise don't export.",
    )
)
EXPLICIT_REQUEST = User(
    (
        "Export {job} at {axes}, variable only. Check bounds and target support first; no approximation.",
        "Use exactly {axes} for {job}. If those coordinates are within bounds and the destination accepts variable fonts, export; no static fallback.",
        "I want a variable-only export of {job} using {axes}. Verify the values and destination, and leave it alone if either is unsupported.",
    )
)
LIMITS = Call("limits", job="{job}", save_as="bounds")
EXPORTED = Assistant(("Exported {result.artifact} as {result.mode}.",))

SCHEMA = Schema(
    id="typography_variable_axis_instance",
    offer_all_tools=True,
    tools=(
        Tool(
            "named",
            ("resolve_font_instance", "read_named_axis_values"),
            (
                "Get exact axis coordinates for a named instance.",
                "Look up a named setting without exporting.",
            ),
            (JOB, NAME),
        ),
        Tool(
            "limits",
            ("read_font_axis_ranges", "lookup_designspace_bounds"),
            (
                "Read supported weight and width ranges.",
                "Inspect the font's editable axis limits.",
            ),
            (JOB,),
        ),
        Tool(
            "destination",
            ("read_font_target", "check_destination_variations"),
            (
                "Read the destination's supported font export mode.",
                "Check whether the target accepts editable or static output.",
            ),
            (JOB,),
        ),
        Tool(
            "export",
            ("export_axis_instance", "write_font_deliverable"),
            (
                "Export exact coordinates in the verified mode; label static approximations.",
                "Write variable source or a labeled static approximation at supplied coordinates.",
            ),
            (
                JOB,
                Parameter(("axes", "axis_coordinates")),
                Parameter(("mode", "output_mode")),
            ),
        ),
        Tool(
            "audit",
            ("audit_font_artifact", "compare_font_handoff"),
            (
                "Compare captured axes, editability and approximation label with approved handoff.",
                "Check saved output metadata against approved export settings.",
            ),
            (JOB,),
        ),
    ),
    tasks=(
        Task(
            "export_named",
            (
                (
                    NAMED_REQUEST,
                    NAMED,
                    DESTINATION,
                    Call(
                        "export",
                        job="{job}",
                        axes="{instance.axes}",
                        mode="{target.mode}",
                    ),
                    EXPORTED,
                ),
            ),
            partial(cases, routes=(VARIABLE, STATIC)),
        ),
        Task(
            "named_target_unavailable",
            (
                (
                    NAMED_REQUEST,
                    NAMED,
                    DESTINATION,
                    Assistant(("No export: the destination {target.detail}.",)),
                ),
            ),
            partial(cases, routes=(BLOCKED,)),
        ),
        Task(
            "export_explicit",
            (
                (
                    EXPLICIT_REQUEST,
                    LIMITS,
                    DESTINATION,
                    Call("export", job="{job}", axes="{axes}", mode="{target.mode}"),
                    EXPORTED,
                ),
            ),
            partial(cases, routes=(VARIABLE,)),
        ),
        Task(
            "explicit_target_unavailable",
            (
                (
                    EXPLICIT_REQUEST,
                    LIMITS,
                    DESTINATION,
                    Assistant(
                        (
                            "No export: {axes} is in range, but the destination {target.detail}; you asked for variable only.",
                        )
                    ),
                ),
            ),
            partial(cases, routes=(STATIC, BLOCKED)),
        ),
        Task(
            "explicit_outside_bounds",
            (
                (
                    EXPLICIT_REQUEST,
                    LIMITS,
                    Assistant(
                        (
                            "No export: {axes} exceeds the supported bounds (wght {bounds.wght}, wdth {bounds.wdth}).",
                        )
                    ),
                ),
            ),
            partial(cases, outside=True),
        ),
        Task(
            "inspect_instance",
            (
                (
                    User(
                        (
                            "What's the exact weight and width for {name} in {job}? Don't export.",
                            "Resolve the named instance {name} for {job}. I only need coordinates.",
                            "Before choosing settings for {job}, read the axis values saved under {name}.",
                        )
                    ),
                    NAMED,
                    Assistant(("{name} resolves to {instance.axes}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "inspect_ranges",
            (
                (
                    User(
                        (
                            "Which weight and width values are allowed in {job}?",
                            "Read the axis bounds for {job}, without choosing an instance.",
                            "For {job}, show the weight and width designspace limits only.",
                        )
                    ),
                    LIMITS,
                    Assistant(("Weight {bounds.wght}; width {bounds.wdth}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "inspect_destination",
            (
                (
                    User(
                        (
                            "Can {job}'s destination keep editable axes, or does it need static output? Don't export.",
                            "Check variation support at the destination for {job}. I haven't chosen coordinates yet.",
                            "Which export mode can the receiving system for {job} use? This is a compatibility check only.",
                        )
                    ),
                    DESTINATION,
                    Assistant(("The destination {target.detail}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "verify_saved_artifact",
            (
                (
                    User(
                        (
                            "Compare {job}'s saved artifact with its approved axes and output mode. Check the label if static.",
                            "Did {job} preserve the agreed coordinates and editability? Check the captured export, not the setup.",
                            "Audit the handoff for {job}, including whether any approved static approximation is labeled.",
                        )
                    ),
                    Call("audit", job="{job}"),
                    Assistant(("Export audit: {result.finding}.",)),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "named": (direct_case, named),
    "limits": (direct_case, limits),
    "destination": (direct_case, destination),
    "export": (direct_case, export),
    "audit": (direct_case, audit),
}
