"""Prepare a picture-frame handoff without converting observations into scope."""

from functools import partial
from itertools import product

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


FRAMES = ("oak", "beech", "pine", "ash", "maple", "walnut", "birch", "poplar")
POSITIONS = (
    "top left",
    "top right",
    "bottom left",
    "bottom right",
    "top center",
    "bottom center",
)
CRACKS = ("hairline", "short", "open", "branching", "shallow")
REQUESTS = (
    "inspect the hanger",
    "tighten the backing clips",
    "reseat the backing",
    "check the stand hinge",
    "replace the hanging cord",
    "check the loose swivel tab",
)
ACTIONS = (
    "back wipe",
    "removal of one clip",
    "stand test",
    "tightening one screw",
    "lifting the backing",
    "dust brushing",
    "untying the old cord",
    "swivel tab check",
)


def _cases(rng, count, *, issue="complete"):
    requests = ("blank",) if issue == "no_scope" else REQUESTS
    actions = ("blank",) if issue == "unknown_attempt" else ACTIONS
    combinations = list(product(FRAMES, POSITIONS, CRACKS, requests, actions))
    for frame, position, crack, request, action in rng.sample(combinations, count):
        mark = "attempted"
        scope_area = "blank" if issue == "unknown_scope_area" else rng.choice(POSITIONS)
        trim_area = rng.choice(POSITIONS)
        inspection = f"seen/{trim_area}/{crack}"
        if issue == "planned_not_attempted":
            mark = "proposed"
        elif issue == "denied_not_attempted":
            mark = "ruled out"
        elif issue == "unverified_trim":
            inspection = f"reported only/{trim_area}/{crack}"
        yield {
            "intake": f"{frame}/{scope_area}/{request}",
            "prior": f"{frame}/{position}/{mark}/{action}",
            "inspection": f"{frame}/{inspection}",
        }


def _prior_cases(rng, count):
    for frame, area, action in rng.sample(
        list(product(FRAMES, POSITIONS, ACTIONS)), count
    ):
        yield {"prior": f"{frame}/{area}/proposed/{action}"}


def _trim_cases(rng, count, *, sketch=False):
    for frame, area, crack in rng.sample(
        list(product(FRAMES, POSITIONS, CRACKS)), count
    ):
        if sketch:
            yield {"sketch": f"{frame}/{area}/{crack}"}
        else:
            yield {"inspection": f"{frame}/reported only/{area}/{crack}"}


def _request(intake):
    _, area, request = intake.split("/")
    return {"requested": request, "area": area}


def _prior(prior):
    _, position, mark, action = prior.split("/")
    if mark == "proposed":
        return f"Proposed near {position}: {action}. No attempt recorded."
    if mark == "ruled out":
        return (
            f"Ruled out near {position}: {action}. No attempt documented in this entry."
        )
    if action == "blank":
        return f"Work was marked attempted near {position}, but no action was named."
    return f"Attempted near {position}: {action}."


def _trim(inspection):
    _, source, position, crack = inspection.split("/")
    location = "at an unspecified spot" if position == "blank" else f"at {position}"
    if source != "seen":
        return f"{crack.capitalize()} trim crack {location} was reported but not independently observed."
    return f"Observed {crack} trim crack {location}."


def _handoff(requested, area, prior, inspection):
    if requested == "blank":
        scope = "No owner request recorded; confirm scope before assigning work."
    elif area == "blank":
        scope = f"Owner request: {requested}. Confirm the area before assigning work."
    else:
        scope = f"Owner scope: {requested} at {area} only."
    return f"{scope} {_prior(prior)} {_trim(inspection)} Trim repair is not authorized."


def _frame_description(sketch):
    frame, position, crack = sketch.split("/")
    return f"{frame} frame; sketch describes {crack} trim damage at {position}. The sketch is not a work order."


INTAKE = Parameter(("intake", "owner_line"))
PRIOR = Parameter(("prior", "work_log_line"))
INSPECTION = Parameter(("inspection", "trim_line"))
HANDOFF = User(
    (
        "Prepare the frame volunteer handoff. Owner (wood/area/request): {intake}; prior log (wood/area/status/work): {prior}; trim inspection (wood/source/area/crack): {inspection}.",
        "Separate the owner's scope, actual past work and trim observation for the next volunteer. Intake wood/area/request={intake}; log wood/area/status/work={prior}; check wood/source/area/crack={inspection}.",
        "Write a handoff without expanding scope. Owner card (wood/area/request) {intake}; earlier work (wood/area/status/action) {prior}; separate trim check (wood/source/area/crack) {inspection}.",
    )
)


def _handoff_task(issue):
    return Task(
        issue,
        (
            (
                HANDOFF,
                Call("request", save_as="owner", intake="{intake}"),
                Call(
                    "handoff",
                    requested="{owner.requested}",
                    area="{owner.area}",
                    prior="{prior}",
                    inspection="{inspection}",
                ),
                Assistant(("{result}",)),
            ),
        ),
        partial(_cases, issue=issue),
    )


SCHEMA = Schema(
    id="repair_intake_prior_work_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "request",
            ("read_frame_request", "extract_owner_scope"),
            (
                "Extract only the owner's requested frame work.",
                "Read the request field of the frame intake.",
            ),
            (INTAKE,),
        ),
        Tool(
            "prior",
            ("read_prior_attempt", "interpret_work_log"),
            (
                "Distinguish attempted frame work from plans or exclusions.",
                "Read the work log without adding anything to scope.",
            ),
            (PRIOR,),
        ),
        Tool(
            "trim",
            ("read_trim_observation", "check_crack_sighting"),
            (
                "Report whether trim damage was actually seen.",
                "Distinguish a witnessed crack from a secondhand report.",
            ),
            (INSPECTION,),
        ),
        Tool(
            "handoff",
            ("draft_frame_handoff", "prepare_volunteer_brief"),
            (
                "Draft scope, prior attempts and trim findings separately.",
                "Build a frame handoff without adding work.",
            ),
            (
                Parameter(("requested", "owner_scope")),
                Parameter(("area", "requested_area")),
                PRIOR,
                INSPECTION,
            ),
        ),
        Tool(
            "sketch",
            ("describe_frame_sketch", "read_trim_diagram"),
            (
                "Describe the frame and damage marked on a sketch.",
                "Read the sketch's frame wood and crack location.",
            ),
            (Parameter(("sketch", "diagram_line")),),
        ),
    ),
    tasks=(
        *map(
            _handoff_task,
            (
                "complete",
                "planned_not_attempted",
                "denied_not_attempted",
                "no_scope",
                "unknown_attempt",
                "unverified_trim",
                "unknown_scope_area",
            ),
        ),
        Task(
            "prior_only",
            (
                (
                    User(
                        (
                            "What did the earlier volunteer try? Work log wood/area/status/action: {prior}.",
                            "Interpret just the prior log {prior} (wood/area/status/action). Skip scope and inspection.",
                            "From the work history {prior}, read what was actually attempted. Fields: wood/area/status/action.",
                        )
                    ),
                    Call("prior", prior="{prior}"),
                    Assistant(("{result}",)),
                ),
            ),
            _prior_cases,
        ),
        Task(
            "inspection_only",
            (
                (
                    User(
                        (
                            "Did anyone actually see the trim crack? Inspection (wood/source/area/crack): {inspection}.",
                            "Report the inspector's trim finding, not what to repair. Wood/source/area/crack: {inspection}.",
                            "Read this trim check {inspection} (wood/source/area/crack) and say what was witnessed.",
                        )
                    ),
                    Call("trim", inspection="{inspection}"),
                    Assistant(("{result}",)),
                ),
            ),
            _trim_cases,
        ),
        Task(
            "sketch_only",
            (
                (
                    User(
                        (
                            "Describe the wood and crack marked on this trim sketch (wood/area/crack): {sketch}.",
                            "I need the location and shape drawn for the trim, not an inspection. Sketch: {sketch} (wood/area/crack).",
                            "Read the frame diagram as drawn: {sketch}. Fields: wood/area/crack.",
                        )
                    ),
                    Call("sketch", sketch="{sketch}"),
                    Assistant(("{result}",)),
                ),
            ),
            partial(_trim_cases, sketch=True),
        ),
    ),
)

SIMULATIONS = {
    "request": (direct_case, _request),
    "prior": (direct_case, _prior),
    "trim": (direct_case, _trim),
    "handoff": (direct_case, _handoff),
    "sketch": (direct_case, _frame_description),
}
