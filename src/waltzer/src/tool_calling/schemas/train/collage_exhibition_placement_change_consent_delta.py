"""Keep adjacency approvals tied to their ordered neighbours and numbered seam."""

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


def _seams(order):
    return {
        (index, left, right)
        for index, (left, right) in enumerate(zip(order, order[1:]), 1)
    }


def _show(seams):
    return (
        ", ".join(f"{left}/{right}@{index}" for index, left, right in sorted(seams))
        or "none"
    )


def _swap(order, index):
    return order[:index] + order[index : index + 2][::-1] + order[index + 2 :]


def _walls():
    rng = Random(78106)
    for code in rng.sample(range(4096), 2048):
        before = "".join(rng.sample("ABCDEFGHJKLMNPRSTVW", 5))
        revised = _swap(before, rng.randrange(4))
        if rng.random() < 0.32:
            revised = revised[1:] + revised[0]
        walked = _swap(revised, rng.randrange(4)) if rng.random() < 0.36 else revised
        approved = {seam for seam in sorted(_seams(before)) if rng.random() < 0.65}
        yield f"{code:03x}", (before, revised, walked, approved)


WALLS = dict(_walls())


def _before(wall):
    return {"order": WALLS[wall][0]}


def _after(wall):
    return {"order": WALLS[wall][1]}


def _grants(wall):
    return {"approvals": _show(WALLS[wall][3])}


def _compare(wall):
    before, revised, _, approved = WALLS[wall]
    old, new = _seams(before), _seams(revised)
    return {
        "revised": revised,
        "out_of_scope": _show(approved - new),
        "persistent": _show(approved & new),
        "new_unfiled": _show(new - old),
        "unchanged_unfiled": _show((new & old) - approved),
    }


def _walk(wall, order):
    observed = WALLS[wall][2]
    return (
        {"match": "yes"} if order == observed else {"match": "no", "observed": observed}
    )


def _cases(rng, count):
    for wall in rng.sample(list(WALLS), count):
        yield {"wall": wall}


def _observed(match):
    def cases(rng, count):
        candidates = [
            wall
            for wall, (_, revised, walked, _) in WALLS.items()
            if (revised == walked) == match
        ]
        for wall in rng.sample(candidates, count):
            yield {"wall": wall}

    return cases


WALL = Parameter(("wall", "collage_wall"))
DELTA = Call("delta", wall="{wall}", save_as="delta")
WALK = Call("walk", wall="{wall}", order="{delta.revised}", save_as="walk")
REPORT = "Out of scope: {delta.out_of_scope}. Still approved: {delta.persistent}. No evidence at new seams: {delta.new_unfiled}; at unchanged seams: {delta.unchanged_unfiled}."
RECONCILE = User(
    (
        "Give me the consent changes for wall {wall} only if a walk-through agrees with the revised plan. Sort out lapsed grants, retained grants and missing evidence; read-only.",
        "Check the placement consent delta for {wall} against the independent wall walk. Only use the proposed adjacency findings if the order matches. Don’t update anything.",
        "For {wall}, I need to know what consent carries over and where evidence is missing. Compare the proposed order with the wall walk; don't rely on the delta if they disagree.",
    )
)

SCHEMA = Schema(
    id="collage_exhibition_placement_change_consent_delta",
    tools=(
        Tool(
            "before",
            ("read_original_wall_order", "previous_collage_sequence"),
            (
                "Show the prior panel order left to right.",
                "Read the archived pre-change positions.",
            ),
            (WALL,),
        ),
        Tool(
            "after",
            ("read_revised_wall_order", "proposed_collage_sequence"),
            (
                "Read the proposed panel order left to right.",
                "Show the revised plan, not the wall observation.",
            ),
            (WALL,),
        ),
        Tool(
            "grants",
            ("read_seam_consent", "adjacency_approval_ledger"),
            (
                "Read grants as left/right@seam, numbered from 1.",
                "List approved ordered neighbours with exact seam numbers.",
            ),
            (WALL,),
        ),
        Tool(
            "delta",
            ("compare_adjacency_consent", "scoped_seam_delta"),
            (
                "Compare plans and grants by ordered pair and seam; flag missing records.",
                "Compute which grants lapse or persist and which revised seams lack evidence.",
            ),
            (WALL,),
        ),
        Tool(
            "walk",
            ("compare_wall_walk", "witness_panel_order"),
            (
                "Compare the claimed order to the separate walk-through record.",
                "Check the proposed panel sequence against an independent walk.",
            ),
            (WALL, Parameter(("order", "claimed_sequence"))),
        ),
    ),
    tasks=(
        Task(
            "original",
            (
                (
                    User(
                        (
                            "What was the old left-to-right order on wall {wall}?",
                            "Read the archived, pre-change positions for {wall}.",
                            "For {wall}, give me the original sequence, not the revised plan.",
                        )
                    ),
                    Call("before", wall="{wall}"),
                    Assistant(("Original left to right: {result.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "revised",
            (
                (
                    User(
                        (
                            "What order does the revised plan show for wall {wall}? Plan only.",
                            "Read the proposed left-to-right sequence for wall {wall}.",
                            "For {wall}, I only need the planned new positions, not what was observed.",
                        )
                    ),
                    Call("after", wall="{wall}"),
                    Assistant(("Proposed left to right: {result.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "grants",
            (
                (
                    User(
                        (
                            "Which ordered neighbours and seams have filed approval on {wall}?",
                            "Just read the consent ledger for wall {wall}; include the exact seam scopes.",
                            "List the approved adjacency scopes on {wall}, before interpreting any changes.",
                        )
                    ),
                    Call("grants", wall="{wall}"),
                    Assistant(("Filed scopes (left/right@seam): {result.approvals}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proposed_delta",
            (
                (
                    User(
                        (
                            "Compare original and revised placements on {wall} against the grants. Which approvals lapse, persist or lack evidence? On paper only.",
                            "For {wall}, I need the planned scope delta: invalidated grants, surviving ones and seams not covered, even if unchanged.",
                            "Use the two plans for {wall} to separate out-of-scope approvals from unchanged approvals and missing consent records. No walk-through needed.",
                        )
                    ),
                    DELTA,
                    Assistant((REPORT,)),
                ),
            ),
            _cases,
        ),
        Task(
            "walk_agrees",
            ((RECONCILE, DELTA, WALK, Assistant(("The walk matches. " + REPORT,))),),
            _observed(True),
        ),
        Task(
            "walk_disagrees",
            (
                (
                    RECONCILE,
                    DELTA,
                    WALK,
                    Assistant(
                        (
                            "The plan says {delta.revised}; the walk observed {walk.observed}. I wouldn’t rely on the planned consent delta.",
                        )
                    ),
                ),
            ),
            _observed(False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "before": (direct_case, _before),
    "after": (direct_case, _after),
    "grants": (direct_case, _grants),
    "delta": (direct_case, _compare),
    "walk": (direct_case, _walk),
}
