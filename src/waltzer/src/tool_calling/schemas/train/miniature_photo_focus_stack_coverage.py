"""Compare recorded focus intervals with an independent subject depth survey."""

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


PARTS = (
    "crest",
    "visor",
    "shoulder",
    "shield",
    "boot",
    "base rim",
    "spear tip",
    "pack",
)


def _fixtures():
    rng = Random(54091)
    modes = ["covered"] * 420 + ["gap", "missing", "both"] * 140
    rng.shuffle(modes)
    used_intervals, used_surveys, used_setups = set(), set(), set()
    for stack, ledger, mode in zip(
        rng.sample(range(10000, 99999), len(modes)),
        rng.sample(range(10000, 99999), len(modes)),
        modes,
        strict=True,
    ):
        while True:
            near = rng.randrange(95, 201)
            first = near + rng.randrange(4, 12)
            second = first + rng.randrange(2, 8)
            far = second + rng.randrange(8, 19)
            intervals = [(near, first), (second, far)]
            parts = rng.sample(PARTS, 3)
            values = [
                rng.choice((near, first, rng.randint(near, first))),
                rng.randint(second, far),
                rng.choice((second, far, rng.randint(second, far))),
            ]
            if mode in ("gap", "both"):
                values[rng.randrange(3)] = rng.randrange(first + 1, second)
            if mode in ("missing", "both"):
                values[
                    rng.choice(
                        [i for i, d in enumerate(values) if not first < d < second]
                    )
                ] = None
            survey = sorted(zip(parts, values, strict=True))
            interval_key = tuple(intervals)
            survey_key = tuple(survey)
            if interval_key not in used_intervals and survey_key not in used_surveys:
                used_intervals.add(interval_key)
                used_surveys.add(survey_key)
                break
        while True:
            setup = (
                rng.choice(("near to far", "far to near")),
                rng.choice(("scrim", "bounce", "softbox")),
                rng.choice((60, 85, 90, 100, 105, 120)),
                rng.randrange(2, 101) / 10,
            )
            if setup not in used_setups:
                used_setups.add(setup)
                break
        rng.shuffle(intervals)
        missing = [part for part, depth in survey if depth is None]
        gaps = [
            (part, depth)
            for part, depth in survey
            if depth is not None
            and not any(low <= depth <= high for low, high in intervals)
        ]
        covered = [
            part
            for part, _ in survey
            if part not in missing and not any(part == p for p, _ in gaps)
        ]
        clauses = (
            [f"Covered by recorded intervals: {', '.join(covered)}."] if covered else []
        )
        if gaps:
            clauses.append(
                "Outside every recorded interval: "
                + ", ".join(f"{p} ({d} mm)" for p, d in gaps)
                + "."
            )
        if missing:
            clauses.append(
                f"No calibrated depth for {', '.join(missing)}; coverage there is unknown."
            )
        complete = not gaps and not missing
        receipt = f"{rng.getrandbits(40):010x}"
        targets = ", ".join(sorted(parts))
        posted = (
            rng.choice(
                ("same", "same", "same", "wrong scope", "stale receipt", "missing")
            )
            if complete
            else "missing"
        )
        exported_receipt = (
            f"{rng.getrandbits(40):010x}" if posted == "stale receipt" else receipt
        )
        exported_points = min(parts) if posted == "wrong scope" else targets
        export = (
            {
                "receipt": exported_receipt,
                "covered_points": exported_points,
                "claim": "interval coverage",
            }
            if posted != "missing"
            else {"entry": None}
        )
        yield (
            f"FS-{stack}",
            {
                "ledger": f"L-{ledger}",
                "intervals": intervals,
                "survey": survey,
                "complete": complete,
                "coverage": " ".join(clauses),
                "targets": targets,
                "receipt": receipt,
                "export": export,
                "setup": setup,
            },
        )


STACKS = dict(_fixtures())
LEDGERS = {record["ledger"]: record["export"] for record in STACKS.values()}


def _intervals(stack):
    return {"intervals_mm": STACKS[stack]["intervals"]}


def _survey(stack):
    return {"point_depth_mm": dict(STACKS[stack]["survey"])}


def _setup(stack):
    direction, diffuser, focal, step = STACKS[stack]["setup"]
    return {
        "direction": direction,
        "diffuser": diffuser,
        "focal_mm": focal,
        "step_mm": step,
    }


def _save(stack, covered_points):
    record = STACKS[stack]
    if not record["complete"] or covered_points != record["targets"]:
        return {"accepted": False}
    return {"receipt": record["receipt"], "ledger": record["ledger"]}


def _export(ledger):
    return LEDGERS[ledger]


def _verification(record):
    entry = record["export"]
    if "receipt" not in entry:
        return "No entry is visible in the export; the write isn't verified."
    if entry["receipt"] != record["receipt"]:
        return "The reader shows a different receipt, so this write isn't verified."
    if (entry["covered_points"], entry["claim"]) != (
        record["targets"],
        "interval coverage",
    ):
        return "The receipt matches, but the exported note differs. The full note isn't verified."
    return "The exported receipt, covered points and interval-only claim match."


def _cases(rng, count, *, complete=None):
    pool = [
        key
        for key, record in STACKS.items()
        if complete is None or complete == record["complete"]
    ]
    for stack in rng.sample(pool, count):
        record = STACKS[stack]
        direction, diffuser, focal, step = record["setup"]
        near_far = "; ".join(f"{near}–{far} mm" for near, far in record["intervals"])
        surveyed = "; ".join(
            f"{p}: {d} mm" if d is not None else f"{p}: not calibrated"
            for p, d in record["survey"]
        )
        yield {
            "stack": stack,
            "coverage": record["coverage"],
            "targets": record["targets"],
            "check": _verification(record),
            "near_far": near_far,
            "surveyed": surveyed,
            "rig": f"{direction}, {diffuser}, {focal} mm lens, {step:g} mm rail step",
        }


STACK = Parameter(("stack", "series"))
LEDGER = Parameter(("ledger", "log_ref"))
INTERVALS = Call("intervals", stack="{stack}", save_as="recorded")
SURVEY = Call("survey", stack="{stack}", save_as="depths")
APPLY = User(
    (
        "For {stack}, log interval coverage only if every surveyed point has a calibrated depth in a recorded interval. Check the export.",
        "Check all points on {stack}; save an interval coverage note only if the survey and intervals prove full coverage, then verify the export.",
        "If recorded intervals include every independently measured point on {stack}, with none unmeasured, write that coverage note and check the exported entry.",
    )
)


def _task(name, steps, complete=None):
    return Task(name, (steps,), partial(_cases, complete=complete))


SCHEMA = Schema(
    "miniature_photo_focus_stack_coverage",
    (
        Tool(
            "intervals",
            ("read_focus_intervals", "stack_dof_log"),
            (
                "Read recorded closed focus intervals (mm).",
                "Find saved near/far limits on the survey axis.",
            ),
            (STACK,),
        ),
        Tool(
            "survey",
            ("read_depth_survey", "calibrated_subject_points"),
            (
                "Read calibrated point depths on the stack axis.",
                "Look up independent depths; null means unmeasured.",
            ),
            (STACK,),
        ),
        Tool(
            "save",
            ("save_coverage_note", "record_interval_coverage"),
            (
                "Save sorted comma-separated points, not sharpness.",
                "Log interval-only coverage; give points sorted and comma-separated.",
            ),
            (STACK, Parameter(("covered_points", "points"))),
        ),
        Tool(
            "export",
            ("read_coverage_export", "inspect_focus_ledger"),
            (
                "Read the note in the independent ledger export.",
                "Check the reader's entry for a ledger reference.",
            ),
            (LEDGER,),
        ),
        Tool(
            "setup",
            ("read_stack_setup", "get_focus_rig_notes"),
            (
                "Read rail direction, diffuser, lens and step.",
                "Look up physical setup, not subject depths.",
            ),
            (STACK,),
        ),
    ),
    (
        _task(
            "interval_log",
            (
                User(
                    (
                        "List the recorded near and far limits for {stack}.",
                        "What intervals were recorded for {stack}? No coverage judgment.",
                        "Pull the raw depth-of-field bounds for {stack}.",
                    )
                ),
                INTERVALS,
                Assistant(("Recorded intervals: {near_far}.",)),
            ),
        ),
        _task(
            "depth_survey",
            (
                User(
                    (
                        "Which subject depths were independently calibrated for {stack}?",
                        "Show the point-by-point depth survey for {stack}.",
                        "Read the measured depths and any blanks on {stack}.",
                    )
                ),
                SURVEY,
                Assistant(("Survey: {surveyed}.",)),
            ),
        ),
        _task(
            "rig_setup",
            (
                User(
                    (
                        "Read the capture rig settings for {stack}.",
                        "What lens, rail and diffuser setup was used for {stack}?",
                        "Pull the physical setup notes for {stack}, not the depth survey.",
                    )
                ),
                Call("setup", stack="{stack}"),
                Assistant(("{rig}.",)),
            ),
        ),
        _task(
            "coverage_preview",
            (
                User(
                    (
                        "Does {stack} cover every subject point by the recorded intervals? Leave the ledger alone.",
                        "Give me a read-only interval coverage check for {stack}; separate gaps from unmeasured points.",
                        "Review the recorded depth ranges against calibrated points on {stack}. No logging.",
                    )
                ),
                INTERVALS,
                SURVEY,
                Assistant(("{coverage} This does not establish image sharpness.",)),
            ),
        ),
        _task(
            "coverage_log_a",
            (
                APPLY,
                INTERVALS,
                SURVEY,
                Call(
                    "save", stack="{stack}", covered_points="{targets}", save_as="write"
                ),
                Call("export", ledger="{write.ledger}"),
                Assistant(
                    (
                        "Coverage note submitted for {targets} (receipt {write.receipt}). {check} No sharpness claim.",
                    )
                ),
            ),
            True,
        ),
        _task(
            "coverage_log_b",
            (
                APPLY,
                INTERVALS,
                SURVEY,
                Assistant(("{coverage} I didn't write a full-coverage note.",)),
            ),
            False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "intervals": (direct_case, _intervals),
    "survey": (direct_case, _survey),
    "save": (direct_case, _save),
    "export": (direct_case, _export),
    "setup": (direct_case, _setup),
}
