"""Allocate yarn by panel, keeping a dye-lot change off unapproved lines."""

from functools import partial
from random import Random

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


def _samples():
    rng = Random(684)
    stock = {}
    panels = rng.sample(range(1 << 24), 1000)
    for index, panel in enumerate(panels):
        need = rng.randrange(42, 181)
        seam = rng.randrange(12, need - 11)
        scenario = index % 5
        if scenario == 0:  # A alone, even if a seam is permitted
            seam = rng.choice((0, seam))
            a, b = need + rng.randrange(0, 41), rng.randrange(0, 181)
        elif scenario == 1:  # feasible A-to-B join, including exact fits
            a = rng.choice((seam, rng.randrange(seam, need)))
            b = need - seam + rng.choice((0, rng.randrange(1, 41)))
        elif scenario == 2:  # A is short and a join is forbidden
            seam = 0
            a, b = rng.randrange(need), rng.randrange(0, 181)
        elif scenario == 3:  # A cannot reach the seam even with ample B
            a, b = rng.randrange(seam), need - seam + rng.randrange(0, 41)
        else:  # A reaches the seam but B cannot finish
            a, b = rng.randrange(seam, need), rng.randrange(need - seam)
        seen = rng.choice((0, seam, rng.randrange(1, need), rng.randrange(1, need)))
        stock[f"P{panel:06x}"] = (need, seam, a, b, seen)
    return stock


STOCK = _samples()


def read_panel(panel):
    need, seam, *_ = STOCK[panel]
    return {"need_m": need, "seam_m": seam}


def read_lots(panel):
    _, _, a, b, _ = STOCK[panel]
    return {"A_m": a, "B_m": b}


def plan_join(need, seam, a, b):
    need, seam, a, b = map(int, (need, seam, a, b))
    if a >= need:
        return {
            "plan": f"A {need} m",
            "detail": "Lot A covers the panel with no transition.",
        }
    if not seam:
        detail = f"Lot A is short by {need - a} m and this panel allows no lot change."
    elif a < seam:
        detail = f"Lot A is short by {seam - a} m just to reach the permitted seam."
    elif b < need - seam:
        detail = f"Lot B is short by {need - seam - b} m after the permitted seam."
    else:
        return {
            "plan": f"A {seam} m, B {need - seam} m",
            "detail": f"Switch from A to B at the permitted {seam} m seam.",
        }
    return {"detail": detail}


def draft_join_card(panel, allocation):
    need, seam, a, b, _ = STOCK[panel]
    if plan_join(need, seam, a, b).get("plan") != allocation:
        raise ValueError("a feasible allocation is required")
    return f"{panel}: {allocation}."


def read_sample_join(panel):
    return {"observed_m": STOCK[panel][4]}


def cases(rng, count, feasible=None):
    panels = [
        key
        for key, row in STOCK.items()
        if feasible is None or ("plan" in plan_join(*row[:4])) == feasible
    ]
    for panel in rng.sample(panels, count):
        yield {"panel": panel}


def sample_checks(rng, count):
    for index, case in enumerate(cases(rng, count)):
        need, seam, _, _, observed = STOCK[case["panel"]]
        if index % 2:
            alternatives = [
                position
                for position in (
                    0,
                    seam,
                    observed - 1,
                    observed + 1,
                    rng.randrange(1, need),
                )
                if 0 <= position < need and position != observed
            ]
            target, agreement = rng.choice(alternatives), "differs from"
        else:
            target, agreement = observed, "matches"
        yield {**case, "target": str(target), "agreement": agreement}


PANEL = P(("panel", "piece"))
READ_PANEL = Call("read_panel", save_as="spec", panel="{panel}")
READ_LOTS = Call("read_lots", save_as="lots", panel="{panel}")
PLAN = Call(
    "plan_join",
    need="{spec.need_m}",
    seam="{spec.seam_m}",
    a="{lots.A_m}",
    b="{lots.B_m}",
)
DRAFT_REQUEST = User(
    (
        "Draft a join card for {panel} if the stock covers it under its seam rule. Otherwise tell me the shortage.",
        "For {panel}, make an unsaved allocation card only if there's enough yarn without an unapproved lot change.",
        "Check the yarn and seam for {panel}. Draft the allocation if possible; if not, say what blocks it.",
    )
)

SCHEMA = Schema(
    id="craft_yarn_lot_join_plan",
    tools=(
        Tool(
            "read_panel",
            ("read_panel", "knit_requirements"),
            (
                "Read needed meters and the allowed A-to-B seam (0 = none).",
                "Get panel length and permitted lot-change position in meters (0 = forbidden).",
            ),
            (PANEL,),
        ),
        Tool(
            "read_lots",
            ("read_lots", "yarn_on_hand"),
            (
                "Read remaining meters in starting lot A and spare lot B.",
                "Get measured stock for the panel's primary and alternate dye lots.",
            ),
            (PANEL,),
        ),
        Tool(
            "plan_join",
            ("plan_join", "fit_lots_to_panel"),
            (
                "Try A alone, then A-to-B only at the given seam; report shortages.",
                "Evaluate lot continuity from needed length, permitted seam, and A/B stock.",
            ),
            (
                P(("need", "required_m")),
                P(("seam", "join_at_m")),
                P(("a", "primary_m")),
                P(("b", "spare_m")),
            ),
        ),
        Tool(
            "draft_join_card",
            ("draft_join_card", "compose_allocation_card"),
            (
                "Draft an unsaved card for an already feasible allocation.",
                "Write draft card text without reserving any yarn.",
            ),
            (PANEL, P(("allocation", "lot_plan"))),
        ),
        Tool(
            "read_sample_join",
            ("read_sample_join", "inspect_sample_seam"),
            (
                "Read measured lot-change position on the knitted sample (0 = no change).",
                "Get the independently observed switch point in meters (0 = none).",
            ),
            (PANEL,),
        ),
    ),
    tasks=(
        Task(
            "requirements",
            (
                (
                    User(
                        (
                            "How many meters does {panel} take and where may I switch lots?",
                            "Show the length and allowed dye-lot seam for panel {panel}.",
                            "Read the pattern specs for {panel}: yarn needed and lot-change position.",
                        )
                    ),
                    READ_PANEL,
                    Assistant(
                        (
                            "Need {spec.need_m} m. Allowed switch: {spec.seam_m} m (0 means no change allowed).",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "inventory",
            (
                (
                    User(
                        (
                            "How much A and B yarn is on hand for {panel}?",
                            "Read both remaining lot lengths for {panel}, without deciding how to join them.",
                            "Give me the measured stock in the two dye lots assigned to {panel}.",
                        )
                    ),
                    READ_LOTS,
                    Assistant(("Lot A: {lots.A_m} m. Lot B: {lots.B_m} m.",)),
                ),
            ),
            cases,
        ),
        Task(
            "review",
            (
                (
                    User(
                        (
                            "Can {panel} be knit as stocked without breaking its lot-change rule? Just check.",
                            "Review whether the yarn on hand can cover {panel}; don't draft a card.",
                            "Tell me if {panel} can stay in lot A or needs an allowed seam. No card yet.",
                        )
                    ),
                    READ_PANEL,
                    READ_LOTS,
                    PLAN,
                    Assistant(("{result.detail}",)),
                ),
            ),
            cases,
        ),
        Task(
            "draft_feasible",
            (
                (
                    DRAFT_REQUEST,
                    READ_PANEL,
                    READ_LOTS,
                    PLAN,
                    Call(
                        "draft_join_card",
                        save_as="card",
                        panel="{panel}",
                        allocation="{result.plan}",
                    ),
                    Assistant(("Draft only: {card} {result.detail}",)),
                ),
            ),
            partial(cases, feasible=True),
        ),
        Task(
            "draft_short",
            (
                (
                    DRAFT_REQUEST,
                    READ_PANEL,
                    READ_LOTS,
                    PLAN,
                    Assistant(("No card drafted. {result.detail}",)),
                ),
            ),
            partial(cases, feasible=False),
        ),
        Task(
            "verify_sample",
            (
                (
                    User(
                        (
                            "Did sample {panel} follow my intended lot-change position of {target} m (0 = no change)?",
                            "Check {panel}'s fitted sample against the planned switch at {target} m; zero means no switch.",
                            "My plan for {panel} has its join at {target} m (0 for a single lot). Verify against the knitted sample.",
                        )
                    ),
                    Call("read_sample_join", panel="{panel}"),
                    Assistant(
                        (
                            "Observed {result.observed_m} m (0 means no switch); that {agreement} your {target} m plan.",
                        )
                    ),
                ),
            ),
            sample_checks,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_panel": (direct_case, read_panel),
    "read_lots": (direct_case, read_lots),
    "plan_join": (direct_case, plan_join),
    "draft_join_card": (direct_case, draft_join_card),
    "read_sample_join": (direct_case, read_sample_join),
}
