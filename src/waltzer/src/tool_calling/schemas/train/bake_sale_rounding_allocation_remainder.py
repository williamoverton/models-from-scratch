"""Preview proportional whole-cent splits and audit independently drafted splits."""

from fractions import Fraction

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


def _numbers(text):
    return tuple(None if number == "?" else int(number) for number in text.split("/"))


def _show(numbers):
    return "/".join(str(number) for number in numbers)


def _quota(pot, weights):
    values = _numbers(weights)
    if None in values:
        return "a weight is unrecorded", ()
    total = sum(values)
    if total == 0:
        return "the weight total is zero", ()
    return "ready", tuple(divmod(int(pot) * weight, total) for weight in values)


def _floor_view(pot, weights):
    status, quotas = _quota(pot, weights)
    if not quotas:
        return {"floors": "unresolved", "left": "unknown", "status": status}
    floors = [floor for floor, _ in quotas]
    return {"floors": _show(floors), "left": int(pot) - sum(floors), "status": status}


def _allocate(pot, weights, priority):
    status, quotas = _quota(pot, weights)
    if not quotas:
        return {"split": "unresolved", "status": status}
    order = [slot - 1 for slot in _numbers(priority)]
    order.sort(
        key=lambda slot: -quotas[slot][1]
    )  # Stable sort preserves the stated tie order.
    cents = [floor for floor, _ in quotas]
    for slot in order[: int(pot) - sum(cents)]:
        cents[slot] += 1
    return {"split": _show(cents), "status": status}


def _read_weights(weights):
    missing = _numbers(weights).count(None)
    return {"weights": weights, "missing": missing}


def _read_draft(draft):
    amounts = _numbers(draft)
    return {"draft": draft, "total": "unknown" if None in amounts else sum(amounts)}


def _compare(expected, draft):
    observed = _numbers(draft)
    if expected == "unresolved":
        return {"finding": "weights do not support a policy comparison"}
    plan = _numbers(expected)
    if None in observed:
        if any(
            actual is not None and actual != wanted
            for wanted, actual in zip(plan, observed, strict=True)
        ):
            return {
                "finding": "recorded shares violate the policy; missing shares leave the total unknown"
            }
        return {
            "finding": "the recorded shares match, but missing shares prevent verification"
        }
    if sum(plan) != sum(observed):
        return {"finding": "the draft does not total the pot"}
    if plan != observed:
        return {"finding": "the pot balances, but the shares violate the policy"}
    return {"finding": "all shares match the policy"}


def _clerk_draft(pot, weights, order, rng):
    """A separate draft may use another tie order, transfer a cent, or omit a share."""
    quotas = [Fraction(pot * weight, sum(weights)) for weight in weights]
    shares = [int(q) for q in quotas]
    method = rng.randrange(6)
    if method == 1:
        order = list(reversed(order))
    by_remainder = sorted(order, key=lambda slot: quotas[slot - 1] % 1, reverse=True)
    for slot in by_remainder[: pot - sum(shares)]:
        shares[slot - 1] += 1
    slot = rng.randrange(3)
    if method == 2:
        donor = rng.choice([i for i, amount in enumerate(shares) if amount])
        shares[donor] -= 1
        shares[(donor + 1) % 3] += 1
    elif method == 3:
        shares[slot] += 1
    elif method == 4:
        shares[slot] = "?"
    elif method == 5:
        shares[slot] += 1
        shares[(slot + 1) % 3] = "?"
    return _show(shares)


def _cases(rng, count):
    for _ in range(count):
        groups = "/".join(
            rng.sample(("oak", "elm", "ash", "pine", "birch", "cedar"), 3)
        )
        order = rng.sample((1, 2, 3), 3)
        pot = rng.randint(15, 950)
        mode = rng.randrange(5)
        if mode == 0:
            weights = [rng.randint(1, 12)] * 3
            pot = 3 * rng.randint(5, 300) + rng.choice((1, 2))
        else:
            weights = [rng.randint(1, 14) for _ in range(3)]
            if mode == 1:
                weights[rng.randrange(3)] = 0
        draft = _clerk_draft(pot, weights, order, rng)
        if mode == 2:
            weights[rng.randrange(3)] = "?"
        elif mode == 3 and rng.randrange(3) == 0:
            weights = [0, 0, 0]
        yield dict(
            groups=groups,
            pot=str(pot),
            weights=_show(weights),
            priority=_show(order),
            draft=draft,
        )


def _prompts(*variants, evidence):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, variant, *params):
    return Tool(id_, (id_, alias), (desc, variant), tuple(Parameter(p) for p in params))


WEIGHTS = " Shares follow {groups} order. Weights {weights}; ? means unrecorded."
POT = " Pot: {pot} cents."
POLICY = " Split by weight: floor each quota, then give leftover cents by largest fractional part; ties prefer slots {priority} (1-based)."
DRAFT = " Draft in {groups} order: {draft} cents (? = unrecorded)."
AMOUNT = ("pot", "total_cents")
WEIGHT_FIELD = ("weights", "group_weights")
DRAFT_FIELD = ("draft", "proposed_shares")
PLAN = Call("allocate_cents", pot="{pot}", weights="{weights}", priority="{priority}")

SCHEMA = Schema(
    "bake_sale_rounding_allocation_remainder",
    (
        _tool(
            "read_weights",
            "inspect_share_weights",
            "Read recorded weights and count blanks.",
            "Transcribe weights without assuming missing values.",
            WEIGHT_FIELD,
        ),
        _tool(
            "floor_quotas",
            "base_share_cents",
            "Compute floor shares and cents left before rounding up.",
            "Find base cents and remainder pool without awarding it.",
            AMOUNT,
            WEIGHT_FIELD,
        ),
        _tool(
            "allocate_cents",
            "preview_largest_remainders",
            "Preview whole-cent shares by weight and tie order.",
            "Apply largest remainders with an explicit slot priority.",
            AMOUNT,
            WEIGHT_FIELD,
            ("priority", "tie_order"),
        ),
        _tool(
            "read_draft",
            "sum_proposed_shares",
            "Read and sum the clerk's draft, preserving blanks.",
            "Transcribe draft shares and their total if known.",
            DRAFT_FIELD,
        ),
        _tool(
            "check_allocation",
            "audit_share_fairness",
            "Compare a policy split to an independent draft by recipient.",
            "Check both the pot total and draft shares against the plan.",
            ("expected", "policy_shares"),
            DRAFT_FIELD,
        ),
    ),
    (
        Task(
            "weights_only",
            (
                (
                    _prompts(
                        "I haven't agreed to a payout; tell me which weights are recorded.",
                        "Read the weights without treating blank as zero or moving money.",
                        "Before we can split this, what does the weight sheet actually have?",
                        evidence=WEIGHTS,
                    ),
                    Call("read_weights", weights="{weights}"),
                    Assistant(
                        (
                            "{groups} weights: {result.weights}; {result.missing} unrecorded. No money moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "floors_only",
            (
                (
                    _prompts(
                        "Show each initial floor share and leave the extra cents unassigned.",
                        "Give me the base quotas in whole cents and the unallocated pool.",
                        "How much is left after flooring each proportional share? Stop before giving any extras.",
                        evidence=POT + WEIGHTS,
                    ),
                    Call("floor_quotas", pot="{pot}", weights="{weights}"),
                    Assistant(
                        (
                            "Floor cents ({groups}): {result.floors}; cents left: {result.left}. Status: {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "plan_only",
            (
                (
                    _prompts(
                        "Preview the complete whole-cent allocation; don't transfer it.",
                        "Which full-cent shares does this policy produce?",
                        "Work out the split including leftover cents and apply the specified tie order.",
                        evidence=POT + WEIGHTS + POLICY,
                    ),
                    PLAN,
                    Assistant(
                        (
                            "Proposed cents ({groups}): {result.split}. Status: {result.status}. No money moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "draft_only",
            (
                (
                    _prompts(
                        "Read the clerk's draft and report its total if known.",
                        "Give me the posted draft numbers, not a fresh allocation.",
                        "What shares did the clerk propose, and how many cents do they add to?",
                        evidence=DRAFT,
                    ),
                    Call("read_draft", draft="{draft}"),
                    Assistant(
                        (
                            "Draft cents ({groups}): {result.draft}; total {result.total}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "fairness",
            (
                (
                    _prompts(
                        "Compute the policy split and audit the clerk's draft for fairness.",
                        "Does the draft go to the right groups, not just add to the pot?",
                        "Check the clerk's figures against the weighted split, including the tie priority.",
                        evidence=POT + WEIGHTS + POLICY + DRAFT,
                    ),
                    PLAN,
                    Call(
                        "check_allocation",
                        save_as="check",
                        expected="{result.split}",
                        draft="{draft}",
                    ),
                    Assistant(
                        (
                            "Policy cents ({groups}): {result.split} ({result.status}). Audit: {check.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_weights": (direct_case, _read_weights),
    "floor_quotas": (direct_case, _floor_view),
    "allocate_cents": (direct_case, _allocate),
    "read_draft": (direct_case, _read_draft),
    "check_allocation": (direct_case, _compare),
}
