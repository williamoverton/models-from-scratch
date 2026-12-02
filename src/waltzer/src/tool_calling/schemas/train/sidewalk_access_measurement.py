from functools import partial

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


RULES = {"Linden": (120, 3), "Mallow": (135, 2), "Quince": (150, 4)}


def cases(rng, count, *, with_obstruction=True):
    for _ in range(count):
        rulebook = rng.choice(tuple(RULES))
        min_width, max_slope = RULES[rulebook]
        width = min_width + rng.choice((-18, -1, 0, 24, 35))
        start = rng.randrange(2, 45)
        slope_start = start + rng.randrange(2, 8)
        slope_end = slope_start + rng.randrange(3, 9)
        overlap_end = min(start + 8, slope_end)
        station = rng.choice(
            (slope_start - 1, slope_start, slope_start + 1, overlap_end)
        )
        amount = rng.choice((10, 20, 25))
        if rng.random() < 0.5:
            width_note = f"{width * 10} mm"
        else:
            width_note = f"{width / 100:.2f} m"
        yield {
            "survey": f"SW-{rng.randrange(110, 970)}",
            "rulebook": rulebook,
            "width_span": f"{start}-{start + 8}",
            "width_note": width_note,
            "slope_span": f"{slope_start}-{slope_end}",
            "cross_slope": str(max_slope + rng.choice((-1, 0, 1))),
            "obstruction": f"{station}m/{amount}cm"
            if with_obstruction
            else "not measured",
        }


def normalize_width(width_note):
    amount, unit = width_note.split()
    cm = round(float(amount) * {"mm": 0.1, "m": 100, "cm": 1}[unit], 2)
    return {"width_cm": f"{cm:g}"}


def survey_obstruction(survey):
    index = int(survey.split("-")[1])
    station = index % 40 + 5
    projection = (10, 20, 25)[index % 3]
    return {
        "station": station,
        "projection": projection,
        "feature": ("sign foot", "planter rim", "bench foot")[index % 3],
    }


def limits(rulebook):
    width, slope = RULES[rulebook]
    return {"min_width_cm": str(width), "max_cross_slope_pct": str(slope)}


def assess(
    width_span,
    width_note,
    slope_span,
    cross_slope,
    obstruction,
    min_width_cm,
    max_cross_slope_pct,
):
    w0, w1 = map(int, width_span.split("-"))
    s0, s1 = map(int, slope_span.split("-"))
    start, end = max(w0, s0), min(w1, s1)
    cm = float(normalize_width(width_note)["width_cm"])
    station_note, projection_note = obstruction.split("/")
    station = int(station_note.removesuffix("m"))
    projection = int(projection_note.removesuffix("cm"))
    in_overlap = start <= station < end
    available = cm - (projection if in_overlap else 0)
    issues = []
    if available < float(min_width_cm):
        issues.append("width")
    if float(cross_slope) > float(max_cross_slope_pct):
        issues.append("cross slope")
    return {
        "overlap": f"{start}-{end}",
        "available_cm": f"{available:g}",
        "obstruction_applied": "yes" if in_overlap else "no",
        "reason": " and ".join(issues) or "neither limit exceeded",
        "disposition": "refer" if issues else "pass",
    }


def file_disposition(survey, disposition):
    return {"receipt": f"D-{survey.split('-')[1]}", "disposition": disposition}


SURVEY_NOTE = (
    "Survey {survey}, {rulebook} rules: stock width {width_note} from station {width_span} m, "
    "cross slope {cross_slope}% from {slope_span} m, obstruction station/projection {obstruction}. "
    "Treat endpoints as start inclusive and end exclusive. Deduct projection only inside the overlap."
)
REVIEW = User(
    (
        SURVEY_NOTE
        + " Apply the local limits to the overlap; report only, don't file.",
        "Read the local limits and check the common measured stretch without filing. "
        + SURVEY_NOTE,
        "I want a desk disposition, not a register entry. " + SURVEY_NOTE,
    )
)
RULE_LOOKUP = Call("rules", save_as="limits", rulebook="{rulebook}")
ASSESS = Call(
    "assess",
    width_span="{width_span}",
    width_note="{width_note}",
    slope_span="{slope_span}",
    cross_slope="{cross_slope}",
    obstruction="{obstruction}",
    min_width_cm="{limits.min_width_cm}",
    max_cross_slope_pct="{limits.max_cross_slope_pct}",
)
REPORT = Assistant(
    (
        "Overlap: {result.overlap} m. Narrowest clear width: {result.available_cm} cm; obstruction counted: {result.obstruction_applied}. Local disposition: {result.disposition} ({result.reason}). Nothing filed.",
    )
)


SCHEMA = Schema(
    id="sidewalk_access_measurement",
    offer_all_tools=True,
    tools=(
        Tool(
            "normalize",
            ("convert_walkway_width", "normalize_clearance_units"),
            (
                "Convert one field width reading to centimetres.",
                "Interpret the number and unit in a width note.",
            ),
            (Parameter(("width_note", "raw_width")),),
        ),
        Tool(
            "locate",
            ("read_survey_obstruction", "locate_walkway_projection"),
            (
                "Look up the measured obstruction, its station and projection by survey ID.",
                "Read the field obstruction note for a survey without filing a disposition.",
            ),
            (Parameter(("survey", "survey_id")),),
        ),
        Tool(
            "rules",
            ("read_local_walkway_limits", "lookup_survey_rulebook"),
            (
                "Read fictional local minimum width and maximum cross slope by rulebook.",
                "Retrieve the width and cross-slope limits for a named local standard.",
            ),
            (Parameter(("rulebook", "local_standard")),),
        ),
        Tool(
            "assess",
            ("evaluate_shared_walk_interval", "assess_walkway_overlap"),
            (
                "Evaluate known width, slope and obstruction against supplied limits on their shared interval only.",
                "Compute a desk disposition from measured spans, station/projection and local thresholds.",
            ),
            (
                Parameter(("width_span", "width_range")),
                Parameter(("width_note", "measured_width")),
                Parameter(("slope_span", "slope_range")),
                Parameter(("cross_slope", "slope_percent")),
                Parameter(("obstruction", "station_projection")),
                Parameter(("min_width_cm", "width_limit_cm")),
                Parameter(("max_cross_slope_pct", "slope_limit_pct")),
            ),
        ),
        Tool(
            "file",
            ("file_survey_disposition", "enter_walkway_review"),
            (
                "Record an authorized disposition in the fictional survey ledger.",
                "Write a confirmed pass or referral to its survey entry.",
            ),
            (
                Parameter(("survey", "survey_key")),
                Parameter(("disposition", "outcome")),
            ),
        ),
    ),
    tasks=(
        Task(
            "field_units",
            (
                (
                    User(
                        (
                            "Survey {survey} lists {width_note}. What's that in cm? Don't assess it.",
                            "Convert the raw width, {width_note}, on {survey} to centimetres only.",
                            "I need the centimetre value for {survey}'s {width_note} width reading, not a ruling.",
                        )
                    ),
                    Call("normalize", width_note="{width_note}"),
                    Assistant(("The reported width is {result.width_cm} cm.",)),
                ),
            ),
            cases,
        ),
        Task(
            "missing_field_note",
            (
                (
                    User(
                        (
                            SURVEY_NOTE
                            + " I can't authorize a disposition without a measured obstruction position. Pull the survey's obstruction note only.",
                            SURVEY_NOTE
                            + " I haven't got the projection note. Find it by survey ID without recording a ruling.",
                            "The obstruction details are missing. Retrieve the original field note and leave the survey ledger unchanged. "
                            + SURVEY_NOTE,
                        )
                    ),
                    Call("locate", survey="{survey}"),
                    Assistant(
                        (
                            "The {result.feature} projects {result.projection} cm at station {result.station} m. No disposition was recorded.",
                        )
                    ),
                ),
            ),
            partial(cases, with_obstruction=False),
        ),
        Task(
            "local_limits",
            (
                (
                    User(
                        (
                            "What do the fictional {rulebook} walkway rules require for clear width and cross slope?",
                            "Pull the minimum width and maximum cross slope from {rulebook}; don't assess survey {survey}.",
                            "Which width and cross-slope limits apply under the {rulebook} survey rulebook?",
                        )
                    ),
                    Call("rules", rulebook="{rulebook}"),
                    Assistant(
                        (
                            "{rulebook} requires at least {result.min_width_cm} cm and allows cross slope up to {result.max_cross_slope_pct}%.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task("desk_ruling", ((REVIEW, RULE_LOOKUP, ASSESS, REPORT),), cases),
        Task(
            "register_entry",
            (
                (
                    REVIEW,
                    RULE_LOOKUP,
                    ASSESS,
                    REPORT,
                    User(
                        (
                            "Now record that computed disposition on {survey}.",
                            "I approve filing that result for survey {survey}.",
                            "Go ahead and enter the desk disposition you just reported for {survey}.",
                        )
                    ),
                    Call(
                        "file",
                        save_as="entry",
                        survey="{survey}",
                        disposition="{result.disposition}",
                    ),
                    Assistant(
                        (
                            "Filed {entry.disposition} on {survey}; receipt {entry.receipt}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "normalize": (direct_case, normalize_width),
    "locate": (direct_case, survey_obstruction),
    "rules": (direct_case, limits),
    "assess": (direct_case, assess),
    "file": (direct_case, file_disposition),
}
