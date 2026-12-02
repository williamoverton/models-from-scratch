"""Rank rotations by ordered objectives and preserve ties before any adoption."""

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


def _fixtures():
    rng = Random(49022)
    policies, plans, audits = {}, {}, {}
    for case, slate_id in zip(
        *(rng.sample(range(10000, 99999), 1600) for _ in range(2)), strict=True
    ):
        board, slate = f"RB{case}", f"SL{slate_id}"
        names = rng.sample(
            ("Amber", "Dune", "Fern", "Frost", "Lake", "Moss", "Reed", "Slate"), 3
        )
        low_late, low_repeat = rng.randint(1, 3), rng.randint(1, 5)
        high_late, high_repeat = (
            low_late + rng.randint(1, 3),
            low_repeat + rng.randint(1, 4),
        )
        mode = rng.choice(("tradeoff", "tie", "secondary", "disagree", "checker_tie"))
        pairs = [
            (low_late, high_repeat),
            (high_late, low_repeat),
            (high_late, high_repeat),
        ]
        if mode == "tie":
            pairs[:2] = [(low_late, low_repeat)] * 2
        elif mode == "secondary":
            pairs[1] = (low_late, low_repeat)
        candidates = {}
        for name, (late, repeat) in zip(names, pairs, strict=True):
            counts = [late, *(rng.randint(0, late) for _ in range(rng.randint(2, 3)))]
            rng.shuffle(counts)
            candidates[name] = (counts, repeat)
        order = rng.choice(("late,repeats", "repeats,late"))
        # The checker's worksheet is a separate observation, including independent corrections.
        observations = dict(zip(names, pairs, strict=True))
        if mode == "disagree":
            observations[names[2]] = (low_late - 1, low_repeat - 1)
        elif mode == "checker_tie":
            winner = names[0] if order == "late,repeats" else names[1]
            observations[names[2]] = observations[winner]
        elif mode == "tradeoff" and rng.randrange(2):
            observations[names[2]] = (high_late + 1, high_repeat)
        listed = names.copy()
        rng.shuffle(listed)
        policies[board] = {"slate": slate, "order": order}
        plans[slate] = {name: candidates[name] for name in listed}
        audits[slate] = {name: observations[name] for name in reversed(listed)}
    return policies, plans, audits


_POLICIES, _PLANS, _AUDITS = _fixtures()


def _policy(board):
    return _POLICIES[board]


def _proposals(slate):
    return {
        "plans": "; ".join(
            f"{name}: {'/'.join(map(str, late))} late, {repeats} repeats"
            for name, (late, repeats) in _PLANS[slate].items()
        )
    }


def _tiers(scores, order):
    axes = {"late": 0, "repeats": 1}
    first, second = (axes[metric.strip()] for metric in order.split(","))
    groups = {}
    for name, score in scores.items():
        groups.setdefault((score[first], score[second]), []).append(name)
    return [sorted(groups[score]) for score in sorted(groups)]


def _rank(slate, order):
    tiers = _tiers(
        {
            name: (max(counts), repeats)
            for name, (counts, repeats) in _PLANS[slate].items()
        },
        order,
    )
    return {
        "ranking": " > ".join(" = ".join(group) for group in tiers),
        "top": " = ".join(tiers[0]),
    }


def _audit(slate, order):
    return {"top": " = ".join(_tiers(_AUDITS[slate], order)[0])}


def _adopt(board, plan):
    scope = _policy(board)
    top = _rank(**scope)["top"]
    if " = " in top or top != plan or _audit(**scope)["top"] != plan:
        return {"status": "not adopted"}
    return {"status": "adopted", "plan": plan}


def _cases(rng, count, *, branch=None):
    pool = []
    for board, scope in _POLICIES.items():
        if branch is not None:
            top = _rank(**scope)["top"]
            if " = " in top:
                status = "tie"
            else:
                checker = _audit(**scope)["top"]
                if top == checker:
                    status = "verified"
                else:
                    status = (
                        "checker_tie" if top in checker.split(" = ") else "disagree"
                    )
            if status != branch:
                continue
        pool.append({"board": board, "slate": scope["slate"], "order": scope["order"]})
    return rng.sample(pool, count)


BOARD = Parameter(("board", "rotation_board"))
SLATE = Parameter(("slate", "proposal_slate"))
ORDER = Parameter(("order", "priority_order"))
POLICY = Call("policy", board="{board}", save_as="policy")
RANK = Call("rank", slate="{policy.slate}", order="{policy.order}", save_as="rank")
AUDIT = Call("audit", slate="{policy.slate}", order="{policy.order}", save_as="audit")
ADOPT = User(
    (
        "Adopt the sole winner on {board} under its posted priorities only if the independent tally also has it as sole winner.",
        "For {board}, use board policy and record a rotation only if both sources agree on one best plan.",
        "Choose and adopt a plan for {board} only when its policy ranks it first alone and the checker independently agrees.",
    )
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("policy", _policy),
        ("plans", _proposals),
        ("rank", _rank),
        ("audit", _audit),
        ("adopt", _adopt),
    )
}

SCHEMA = Schema(
    id="jigsaw_marathon_rotation_fairness_lexicographic",
    offer_all_tools=True,
    tools=(
        Tool(
            "policy",
            ("read_rotation_policy", "lookup_fairness_rules"),
            (
                "Read a board’s slate and objective order.",
                "Find the proposed slate and its official fairness priorities.",
            ),
            (BOARD,),
        ),
        Tool(
            "plans",
            ("read_rotation_proposals", "list_rotation_loads"),
            (
                "Show per-team late turns and repeat-table totals by plan.",
                "Read proposal counts without ranking the plans.",
            ),
            (SLATE,),
        ),
        Tool(
            "rank",
            ("rank_rotations", "order_fairness_plans"),
            (
                "Rank by comma-separated priorities: late = worst team late turns, repeats = repeat-table total; minimize both.",
                "Order proposals lexicographically on late and repeats (comma-separated), preserving equal scores.",
            ),
            (SLATE, ORDER),
        ),
        Tool(
            "audit",
            ("audit_rotation_winner", "rank_checker_tally"),
            (
                "Return the independent tally’s top tier using the same comma-separated objectives.",
                "Find the top plans from the checker worksheet, not the proposals.",
            ),
            (SLATE, ORDER),
        ),
        Tool(
            "adopt",
            ("adopt_rotation_plan", "record_rotation_choice"),
            (
                "Record a sole policy winner confirmed by the checker.",
                "Adopt a verified rotation plan on its board.",
            ),
            (BOARD, Parameter(("plan", "rotation_name"))),
        ),
    ),
    tasks=(
        Task(
            "policy",
            (
                (
                    User(
                        (
                            "What order is posted for {board}?",
                            "Read the fairness priorities on {board}.",
                            "Which objectives does {board} put first and second?",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "The board lists its priorities in this order: {policy.order}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "loads",
            (
                (
                    User(
                        (
                            "Show the unranked proposal counts for {slate}.",
                            "Read team late-turn loads and table repeats on {slate}.",
                            "I want the raw proposal figures on {slate}, not a winner.",
                        )
                    ),
                    Call("plans", slate="{slate}"),
                    Assistant(("{result.plans}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "custom_rank",
            (
                (
                    User(
                        (
                            "Rank {slate} by {order}, in that order. Keep ties.",
                            "Use priority order {order} to sort the proposals on {slate}. Do not break equal scores.",
                            "For {slate}, give me the ordered tiers with {order} as the priority list.",
                        )
                    ),
                    Call("rank", slate="{slate}", order="{order}"),
                    Assistant(("{result.ranking}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "checker_only",
            (
                (
                    User(
                        (
                            "Using {order} in order, who leads {slate} on the independent checker sheet?",
                            "Who comes first in the checker tally for {slate} with priorities {order}?",
                            "Show the checker’s top tier only for {slate}; priority order {order}.",
                        )
                    ),
                    Call("audit", slate="{slate}", order="{order}"),
                    Assistant(("Checker top: {result.top}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_rank",
            (
                (
                    User(
                        (
                            "Rank the proposals on {board} under the posted policy; do not adopt anything.",
                            "Show the official fairness tiers for {board}, including ties.",
                            "Use {board}’s own priorities to sort the slate. This is advisory only.",
                        )
                    ),
                    POLICY,
                    RANK,
                    Assistant(("{rank.ranking}. Nothing adopted.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "adopt_verified",
            (
                (
                    ADOPT,
                    POLICY,
                    RANK,
                    AUDIT,
                    Call("adopt", board="{board}", plan="{rank.top}"),
                    Assistant(
                        ("Adopted {result.plan}; both sources ranked it first alone.",)
                    ),
                ),
            ),
            partial(_cases, branch="verified"),
        ),
        Task(
            "adopt_tie",
            (
                (
                    ADOPT,
                    POLICY,
                    RANK,
                    Assistant(
                        ("The official top tier is tied: {rank.top}. Nothing adopted.",)
                    ),
                ),
            ),
            partial(_cases, branch="tie"),
        ),
        Task(
            "adopt_disagree",
            (
                (
                    ADOPT,
                    POLICY,
                    RANK,
                    AUDIT,
                    Assistant(
                        (
                            "Proposals favor {rank.top}, but the checker puts {audit.top} first. Nothing adopted.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="disagree"),
        ),
        Task(
            "adopt_checker_tie",
            (
                (
                    ADOPT,
                    POLICY,
                    RANK,
                    AUDIT,
                    Assistant(
                        (
                            "The proposals favor {rank.top}, but the checker has a tie: {audit.top}. Nothing adopted.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="checker_tie"),
        ),
    ),
)
