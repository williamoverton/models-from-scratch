"""Rank label locations by movement, with separately surveyed occlusion."""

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


def _boards():
    rng = Random(491237)
    for code in rng.sample(range(4096), 3072):
        x, y = rng.randrange(25, 70), rng.randrange(5, 25)
        w, h = rng.randrange(5, 12), rng.randrange(3, 9)
        kiss = x - w
        sites = (kiss + rng.randrange(1, w), kiss, kiss - rng.randrange(1, 8))
        start = rng.randint(kiss - 4, kiss + 7)
        grant = rng.choice(sites[:2])
        cap = rng.choice((0, (sites[0] - kiss) * h, w * h))
        edge = rng.choice((True, False))
        drawing = (x, y - 1, x + 18, y + h + 1)
        measured = (x + rng.choice((0, 0, 0, -3, -1, 1)), *drawing[1:])
        yield (
            f"{code:03x}",
            (sites, start, y, w, h, drawing, measured, grant, cap, edge),
        )


BOARDS = dict(_boards())


def _impact(left, top, w, h, protected):
    a, b, c, d = protected
    dx = min(left + w, c) - max(left, a)
    dy = min(top + h, d) - max(top, b)
    return max(0, dx) * max(0, dy), min(dx, dy) == 0


def _mark(impact):
    area, touches = impact
    return f"{area} cm²" if area else "edge contact" if touches else "clear"


def _drawing(board):
    sites, start, y, w, h, rect, *_ = BOARDS[board]
    return {
        "layout": f"x={', '.join(map(str, sites))}; now x={start}; y={y}; label {w}×{h}; protected bounds {rect} (cm)"
    }


def _scope(board):
    grant, cap, edge = BOARDS[board][-3:]
    return {
        "grant": f"Only x={grant}: up to {cap} cm² overlap; edge contact {'allowed' if edge else 'not allowed'}. Clear sites need no grant."
    }


def _rank(board):
    sites, start, y, w, h, rect, _, grant, cap, edge = BOARDS[board]
    eligible = []
    for x in sites:
        impact = _impact(x, y, w, h, rect)
        area, touches = impact
        if not (area or touches) or (x == grant and (area <= cap if area else edge)):
            eligible.append((abs(x - start), x, impact))
    distance, x, impact = min(eligible)
    area, touches = impact
    if area:
        basis = f"site grant up to {cap} cm²"
    elif touches:
        basis = "site allows edge contact"
    else:
        basis = "clear; no grant needed"
    return {"x": x, "drawing": _mark(impact), "shift": distance, "basis": basis}


def _measure(board, x):
    _, _, y, w, h, _, rect, *_ = BOARDS[board]
    return _mark(_impact(int(x), y, w, h, rect))


def _witness(board, x, drawing):
    observed = _measure(board, x)
    plan = _rank(board)
    result = {"survey": observed}
    if x == str(plan["x"]) and drawing == plan["drawing"] == observed:
        result["match"] = "yes"
    else:
        result["match"] = "no"
    return result


def _preview(board, x):
    plan = _rank(board)
    if x != str(plan["x"]) or _witness(board, x, plan["drawing"])["match"] != "yes":
        return {"status": "blocked"}
    return {"status": f"Local overlay at x={x}; board unchanged"}


def _cases(rng, count):
    for board in rng.sample(list(BOARDS), count):
        yield {"board": board}


def _outcome(match):
    def cases(rng, count):
        eligible = []
        for board in BOARDS:
            plan = _rank(board)
            if (_measure(board, plan["x"]) == plan["drawing"]) == match:
                eligible.append(board)
        for board in rng.sample(eligible, count):
            yield {"board": board}

    return cases


BOARD = Parameter(("board", "collage"))
X = Parameter(("x", "label_left"))
RANK = Call("rank", board="{board}", save_as="plan")
WITNESS = Call(
    "witness", board="{board}", x="{plan.x}", drawing="{plan.drawing}", save_as="check"
)
RELAYOUT = User(
    (
        "Board {board}: choose the permitted label site with the smallest move (lower x breaks ties). Make only a local preview if the survey confirms the drawing’s occlusion there.",
        "Find the nearest consent-safe label position for {board}, preferring smaller x on a tie. Preview it locally only if measured contact or overlap agrees exactly with the drawing.",
        "For {board}, minimize horizontal label movement within consent, with ties to smaller x. Show a local overlay only if the independent survey backs the chosen site’s drawn impact.",
    )
)

SCHEMA = Schema(
    id="collage_exhibition_occlusion_consent_relayout",
    tools=(
        Tool(
            "drawing",
            ("read_label_drawing", "label_geometry"),
            (
                "Read drawn label sites, dimensions and protected bounds.",
                "Get candidate coordinates and artwork geometry from the drawing.",
            ),
            (BOARD,),
        ),
        Tool(
            "scope",
            ("read_overlap_grant", "label_consent_terms"),
            (
                "Read site-specific contact and occlusion consent.",
                "Look up the label grant and its limits.",
            ),
            (BOARD,),
        ),
        Tool(
            "rank",
            ("pick_label_site", "rank_consent_safe_sites"),
            (
                "From drawing and grant, pick the least move; tie by lower x.",
                "Find the nearest drawn site allowed by consent, breaking ties by lower x.",
            ),
            (BOARD,),
        ),
        Tool(
            "witness",
            ("check_label_survey", "confirm_site_impact"),
            (
                "Compare survey impact at x against the drawing’s predicted impact.",
                "Check claimed contact or occlusion at x against independent measurements.",
            ),
            (BOARD, X, Parameter(("drawing", "predicted_impact"))),
        ),
        Tool(
            "preview",
            ("preview_label_overlay", "render_label_trial"),
            (
                "Render the verified site as a local overlay; never change the board.",
                "Show a local label overlay at a confirmed placement.",
            ),
            (BOARD, X),
        ),
    ),
    tasks=(
        Task(
            "drawing",
            (
                (
                    User(
                        (
                            "What coordinates and protected bounds are drawn for {board}? Geometry only.",
                            "Read me the drawn sites and dimensions on collage {board}.",
                            "For {board}, I need the drawing measurements, including the current label x and candidate sites.",
                        )
                    ),
                    Call("drawing", board="{board}"),
                    Assistant(("{result.layout}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "scope",
            (
                (
                    User(
                        (
                            "What exactly does the label grant on {board} permit? Don't move anything.",
                            "For {board}, read the consent terms for contact and overlap; no placement yet.",
                            "Which position has a grant on {board}, and what does it cover?",
                        )
                    ),
                    Call("scope", board="{board}"),
                    Assistant(("{result.grant}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "rank_on_paper",
            (
                (
                    User(
                        (
                            "Give me the closest permitted site on the {board} drawing, lower x on a tie. No survey or overlay yet.",
                            "On paper only, where can {board}'s label go with the smallest move? Break ties with smaller x.",
                            "Work from the drawing and consent grant for {board}. Find the least move, then lower x; don't render it.",
                        )
                    ),
                    RANK,
                    Assistant(
                        (
                            "On the drawing, x={plan.x} moves {plan.shift} cm. Impact: {plan.drawing} ({plan.basis}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "confirmed",
            (
                (
                    RELAYOUT,
                    RANK,
                    WITNESS,
                    Call("preview", board="{board}", x="{plan.x}"),
                    Assistant(
                        (
                            "{result.status}. The drawing and survey both show {check.survey}.",
                        )
                    ),
                ),
            ),
            _outcome(True),
        ),
        Task(
            "survey_disagreement",
            (
                (
                    RELAYOUT,
                    RANK,
                    WITNESS,
                    Assistant(
                        (
                            "No overlay. At x={plan.x} the drawing shows {plan.drawing}, but the survey shows {check.survey}.",
                        )
                    ),
                ),
            ),
            _outcome(False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "drawing": (direct_case, _drawing),
    "scope": (direct_case, _scope),
    "rank": (direct_case, _rank),
    "witness": (direct_case, _witness),
    "preview": (direct_case, _preview),
}
