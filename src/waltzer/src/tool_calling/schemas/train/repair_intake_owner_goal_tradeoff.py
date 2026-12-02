"""Combine cardigan condition and owner evidence without choosing for the owner."""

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


COLORS = ("oat", "slate", "rose", "teal", "mustard", "olive", "ink", "cream")
FIBERS = ("wool", "cotton", "alpaca", "linen blend", "acrylic", "cashmere")
ZONES = (
    "right cuff",
    "left cuff",
    "front hem",
    "right elbow",
    "left elbow",
    "pocket edge",
)
CONDITIONS = ("stable loops", "running loops", "thin margin")
KNITS = ("rib", "garter", "seed", "stockinette", "cable")
MENDS = ("loose rows", "firm stitches", "hard ridge", "frayed tails", "lifting edge")


def _cases(rng, count, *, outcome="visible"):
    for color, fiber, zone in rng.sample(list(product(COLORS, FIBERS, ZONES)), count):
        goal = (
            "visible mend"
            if outcome in ("visible", "visible_unchecked")
            else "conceal mend"
        )
        if outcome == "conflict":
            words, box = rng.sample(("visible mend", "conceal mend"), 2)
        elif outcome == "missing":
            words = box = "blank"
        else:
            words, box = rng.choice(((goal, "blank"), ("blank", goal), (goal, goal)))
        condition = (
            "blank" if outcome.endswith("_unchecked") else rng.choice(CONDITIONS)
        )
        yield {
            "item": f"{color} {fiber} cardigan",
            "zone": zone,
            "notes": f"{words}/{box}",
            "condition": f"{zone}/{condition}",
            "label": f"{color}/{fiber}/{zone}/{rng.choice(KNITS)}",
            "old_mend": f"{zone}/{rng.choice(MENDS)}",
        }


def _preference(notes):
    words, box = notes.split("/")
    if words == box == "blank":
        goal = "missing"
    elif words != box and "blank" not in (words, box):
        goal = "conflicting"
    else:
        goal = box if words == "blank" else words
    return {"goal": goal}


def _condition(condition):
    zone, finding = condition.split("/")
    return {
        "zone": zone,
        "finding": "no finding recorded" if finding == "blank" else finding,
    }


def _discuss(goal, condition):
    check = _condition(condition)
    zone, finding = check["zone"], check["finding"]
    caution = {
        "stable loops": "The loops are stable, but the finish still needs a bench check.",
        "running loops": "The running loops need assessment before promising a finish.",
        "thin margin": "The thin margin limits what can be promised about the finish.",
        "no finding recorded": "Get a condition check before advising on a finish.",
    }[finding]
    if goal == "missing":
        decision = "Ask whether the owner wants the mend visible or concealed. No preference is recorded."
    elif goal == "conflicting":
        decision = "The owner notes disagree. Ask which finish they want; do not choose for them."
    elif goal == "visible mend":
        decision = "Carry forward the owner's explicit preference for a visible mend."
    else:
        decision = "Carry forward the owner's preference to conceal the mend, without promising invisibility."
    return f"{zone.capitalize()}: {finding}. {decision} {caution} No repair authorized."


def _construction(label):
    color, fiber, zone, knit = label.split("/")
    return f"Construction note: {color} {fiber}, {knit} knit at the {zone}."


def _mend(old_mend):
    zone, finding = old_mend.split("/")
    return f"Existing mend at the {zone}: {finding}. This is not a finish preference."


NOTES = Parameter(("notes", "owner_entries"))
CONDITION = Parameter(("condition", "condition_line"))
TRADEOFF = User(
    (
        "Advise on finish for this {item}. Owner's equal-weight notes (spoken/checked): {notes}. Bench (area/finding): {condition}. Don't choose for them.",
        "What finish preference can we carry forward for the {item}? Owner words/checkbox: {notes}; condition area/finding: {condition}. Both owner entries count equally.",
        "Combine the owner evidence with the condition of this {item}, without repairing it. Spoken/checked (neither overrides): {notes}. Area/finding: {condition}.",
    )
)


def _tradeoff_task(outcome):
    return Task(
        outcome,
        (
            (
                TRADEOFF,
                Call("preference", save_as="owner", notes="{notes}"),
                Call("discuss", goal="{owner.goal}", condition="{condition}"),
                Assistant(("{result}",)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="repair_intake_owner_goal_tradeoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "preference",
            ("read_owner_finish_notes", "extract_owner_preference"),
            (
                "Read both owner entries for an explicit finish preference.",
                "Identify agreement, conflict or missing owner input.",
            ),
            (NOTES,),
        ),
        Tool(
            "condition",
            ("read_cardigan_condition", "check_knit_finding"),
            (
                "Read the inspected area and its current finding.",
                "Extract garment condition separately from owner goals.",
            ),
            (CONDITION,),
        ),
        Tool(
            "discuss",
            ("advise_cardigan_finish", "compare_goal_with_condition"),
            (
                "Discuss a recorded owner goal against the garment condition.",
                "Combine finish preference and condition without authorizing work.",
            ),
            (Parameter(("goal", "owner_goal")), CONDITION),
        ),
        Tool(
            "construction",
            ("read_knit_construction", "extract_fiber_and_stitch"),
            (
                "Read color, fiber, area and stitch from the construction note.",
                "Describe the local knit and fiber recorded at intake.",
            ),
            (Parameter(("label", "construction_line")),),
        ),
        Tool(
            "mend",
            ("read_existing_mend", "describe_old_patch"),
            (
                "Read the finding on an old mend, not the proposed finish.",
                "Report the condition of the previous repair.",
            ),
            (Parameter(("old_mend", "previous_repair_line")),),
        ),
    ),
    tasks=(
        *map(
            _tradeoff_task,
            (
                "visible",
                "conceal",
                "conflict",
                "missing",
                "visible_unchecked",
                "conceal_unchecked",
            ),
        ),
        Task(
            "owner_only",
            (
                (
                    User(
                        (
                            "Read the {item} owner's entries for the {zone}: {notes} (spoken/checked, equal weight). Is the finish clear?",
                            "Ignore the knit for now. For the {item}'s {zone}, what finish do the equal-weight owner entries support? Spoken/checked: {notes}.",
                            "Tell me only what the {item} owner's notes establish for the {zone}. Spoken/checked (no priority): {notes}.",
                        )
                    ),
                    Call("preference", notes="{notes}"),
                    Assistant(
                        (
                            "Recorded finish preference: {result.goal}. Ask the owner which finish they want.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflict"),
        ),
        Task(
            "condition_only",
            (
                (
                    User(
                        (
                            "Read the {item} condition entry {condition} (area/finding). No finish advice.",
                            "What was seen at the inspected area of the {item}? Area/finding: {condition}.",
                            "Current knit condition only for this {item}: {condition} (area/finding).",
                        )
                    ),
                    Call("condition", condition="{condition}"),
                    Assistant(("At the {result.zone}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "construction_only",
            (
                (
                    User(
                        (
                            "Read the cardigan's construction note (color/fiber/area/knit): {label}.",
                            "What material and stitch are logged on this cardigan? {label} (color/fiber/area/knit).",
                            "Give me the cardigan's recorded knit construction, not a repair goal. Color/fiber/area/knit: {label}.",
                        )
                    ),
                    Call("construction", label="{label}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "old_mend_only",
            (
                (
                    User(
                        (
                            "For the {item}, what does the separate old-mend note say? Area/finding: {old_mend}.",
                            "Report just the prior repair condition on this {item}: {old_mend} (area/finding).",
                            "What is recorded about the existing mend on the {item}? No advice. Area/finding: {old_mend}.",
                        )
                    ),
                    Call("mend", old_mend="{old_mend}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "preference": (direct_case, _preference),
    "condition": (direct_case, _condition),
    "discuss": (direct_case, _discuss),
    "construction": (direct_case, _construction),
    "mend": (direct_case, _mend),
}
