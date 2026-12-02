"""Reconcile temporary public wayfinding signs and stage corrections only as drafts."""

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


PUBLIC_SPACES = (
    "Lobby",
    "Gallery",
    "Atrium",
    "Courtyard",
    "Reading Room",
    "Exhibit Hall",
    "Studio",
)


def _routes():
    rng = Random(10791)
    for number in rng.sample(range(100, 999), 700):
        plan = rng.sample(PUBLIC_SPACES, 3)
        walk = plan.copy()
        for index in rng.sample(range(3), rng.choice((0, 1, 1, 2))):
            walk[index] = rng.choice(
                [space for space in PUBLIC_SPACES if space not in plan]
            )
        if rng.random() < 0.22:
            # The volunteer stopped before recording all the numbered markers.
            walk = walk[: rng.randrange(1, len(plan))]
        draft_index = rng.randrange(len(plan))
        draft = (
            f"{draft_index + 1}={plan[draft_index]}" if rng.random() < 0.45 else "none"
        )
        yield f"N{number}", (plan, walk, draft)


ROUTES = dict(_routes())


def _plan(route):
    return {"sequence": " > ".join(ROUTES[route][0])}


def _walk(route):
    return {"observed": " > ".join(ROUTES[route][1])}


def _compare(route, observed):
    expected = ROUTES[route][0]
    seen = observed.split(" > ")
    differences = [
        (index, sign, planned)
        for index, (sign, planned) in enumerate(zip(seen, expected), 1)
        if sign != planned
    ]
    findings = [
        f"{index}: saw {sign}, plan says {planned}"
        for index, sign, planned in differences
    ]
    if len(seen) != len(expected):
        findings.append(f"logged {len(seen)} of {len(expected)} markers")
        outcome = "incomplete"
    elif len(differences) == 1:
        outcome = "single"
    elif differences:
        outcome = "multiple"
    else:
        outcome = "match"
    correction = "none"
    if outcome == "single":
        index, _, planned = differences[0]
        correction = f"{index}={planned}"
    return {
        "outcome": outcome,
        "finding": "; ".join(findings) or "all markers match in order",
        "correction": correction,
    }


def _save(route, correction):
    comparison = _compare(route, _walk(route)["observed"])
    if comparison["outcome"] != "single" or correction != comparison["correction"]:
        return {"status": "draft unchanged"}
    return {"status": "draft saved"}


def _draft(route):
    return {"pending": ROUTES[route][2]}


def _cases(rng, count, *, outcome=None):
    refs = [
        ref
        for ref in ROUTES
        if outcome is None
        or _compare(ref, _walk(ref)["observed"])["outcome"] == outcome
    ]
    for _ in range(count):
        ref = rng.choice(refs)
        # The direct comparison task is supplied a separate visitor reading.
        observed = ROUTES[ref][1].copy()
        if rng.random() < 0.3:
            i = rng.randrange(len(observed))
            observed[i] = rng.choice(PUBLIC_SPACES)
        yield {"ref": ref, "seen": " > ".join(observed)}


REF = Parameter(("route", "wayfinding_ref"))
WALK = Call("walk", route="{ref}", save_as="walk")
CHECK = Call("compare", route="{ref}", observed="{walk.observed}", save_as="check")
AUTHORIZE = User(
    (
        "Check the latest walk log for {ref} against the temporary plan. Draft a correction only if every marker was read and exactly one differs.",
        "For {ref}, reconcile the logged sign order with the plan. If the walk is complete and has one mismatch, save a local draft; otherwise just report.",
        "Use the walkthrough record for {ref}. Stage one draft arrow fix only for a complete sequence with a single discrepancy.",
    )
)

SCHEMA = Schema(
    id="civic_facility_signage_route_consistency",
    offer_all_tools=True,
    tools=(
        Tool(
            "plan",
            ("approved_arrow_sequence", "read_temp_route_plan"),
            (
                "Read the planned arrow destinations in marker order.",
                "Get the temporary public plan's ordered destinations.",
            ),
            (REF,),
        ),
        Tool(
            "walk",
            ("volunteer_walk_log", "read_marker_observations"),
            (
                "Read the latest walkthrough's observed arrow sequence.",
                "Fetch the numbered-marker readings from the volunteer log.",
            ),
            (REF,),
        ),
        Tool(
            "compare",
            ("compare_arrow_sequence", "reconcile_public_route"),
            (
                "Compare observed destinations with the plan, in marker order.",
                "Report mismatched markers and whether the supplied sequence is complete.",
            ),
            (REF, Parameter(("observed", "walk_sequence"))),
        ),
        Tool(
            "save",
            ("save_arrow_draft", "stage_marker_correction"),
            (
                "Save marker=destination to a local draft, never to the posted signs.",
                "Record the supported single-marker correction without publishing.",
            ),
            (REF, Parameter(("correction", "marker_edit"))),
        ),
        Tool(
            "draft",
            ("pending_arrow_draft", "read_unpublished_correction"),
            (
                "Read the current unpublished marker correction.",
                "Look up a locally drafted sign edit.",
            ),
            (REF,),
        ),
    ),
    tasks=(
        Task(
            "stage_one_fix",
            (
                (
                    AUTHORIZE,
                    WALK,
                    CHECK,
                    Call("save", route="{ref}", correction="{check.correction}"),
                    Assistant(
                        (
                            "{check.finding}. I saved {check.correction} as a local draft only.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="single"),
        ),
        Task(
            "keep_matching_signs",
            (
                (
                    AUTHORIZE,
                    WALK,
                    CHECK,
                    Assistant(
                        (
                            "All logged markers match the plan in order. I left the draft unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="match"),
        ),
        Task(
            "report_multiple_mismatches",
            (
                (
                    AUTHORIZE,
                    WALK,
                    CHECK,
                    Assistant(
                        (
                            "More than one marker differs: {check.finding}. I didn't save a correction.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="multiple"),
        ),
        Task(
            "defer_incomplete_walk",
            (
                (
                    AUTHORIZE,
                    WALK,
                    CHECK,
                    Assistant(
                        (
                            "The walk is incomplete: {check.finding}. I left the draft unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="incomplete"),
        ),
        Task(
            "compare_visitor_report",
            (
                (
                    User(
                        (
                            "For {ref}, I read these arrows in marker order: {seen}. Compare with the temporary plan; don't draft anything.",
                            "Check my sign readings for {ref} ({seen}, earliest marker first) against the plan. No edits.",
                            "I saw {seen} on successive markers for {ref}. Does that agree with the route plan? Just report.",
                        )
                    ),
                    Call("compare", route="{ref}", observed="{seen}"),
                    Assistant(("Comparison: {result.finding}. No draft written.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_planned_order",
            (
                (
                    User(
                        (
                            "What order of arrow destinations does the temporary plan specify for {ref}?",
                            "Read the planned sign sequence for {ref}, not the walkthrough.",
                            "List the planned destinations by marker for {ref}; don't compare with the signs yet.",
                        )
                    ),
                    Call("plan", route="{ref}"),
                    Assistant(("Planned order: {result.sequence}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_logged_order",
            (
                (
                    User(
                        (
                            "What did the volunteer actually record in marker order for {ref}?",
                            "Give me the latest walked sequence for {ref}, without comparing it to the plan.",
                            "Read the arrow destinations that were observed for {ref}. Leave the draft alone.",
                        )
                    ),
                    WALK,
                    Assistant(("Logged order: {walk.observed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_pending_edit",
            (
                (
                    User(
                        (
                            "What's already in the unpublished sign draft for {ref}? Don't add a correction.",
                            "Read the pending marker edit for {ref}; I don't need a new comparison.",
                            "Is there a local correction already drafted for {ref}? Just read it.",
                        )
                    ),
                    Call("draft", route="{ref}"),
                    Assistant(("Pending correction: {result.pending}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "plan": (direct_case, _plan),
    "walk": (direct_case, _walk),
    "compare": (direct_case, _compare),
    "save": (direct_case, _save),
    "draft": (direct_case, _draft),
}
