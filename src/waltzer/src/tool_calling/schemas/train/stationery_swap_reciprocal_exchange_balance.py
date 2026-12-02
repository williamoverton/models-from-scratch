"""Reconcile two partial stationery handoffs in fictional points only."""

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


def _records():
    rng = Random(37681)
    refs = iter(rng.sample(range(10000, 99999), 3600))
    for i in range(1200):
        swap, handoff, credit = (str(next(refs)) for _ in range(3))
        left_item, right_item = rng.sample(
            ("pens", "erasers", "clips", "cards", "labels"), 2
        )
        left_rate, right_rate = rng.randint(1, 4), rng.randint(1, 4)
        left_out = rng.randint(2, 9)
        right_out = rng.randint(2, 9)
        if i % 5 == 0:
            right_rate, right_out = left_rate, left_out
        left_offer, right_offer = (
            left_out + rng.randint(1, 12),
            right_out + rng.randint(1, 12),
        )
        left_signed, right_signed = left_out * left_rate, right_out * right_rate
        if i % 4 == 1:
            left_signed += rng.randint(1, 5)
        elif i % 4 == 2:
            right_signed -= rng.randint(1, 2)
        elif i % 4 == 3:
            # Equal offsets leave the net unchanged but both credits still disagree.
            offset = rng.randint(1, 3)
            left_signed += offset
            right_signed += offset
        yield (
            swap,
            (
                handoff,
                credit,
                left_item,
                right_item,
                left_offer,
                right_offer,
                left_rate,
                right_rate,
                left_out,
                right_out,
                left_signed,
                right_signed,
            ),
        )


_SWAPS = dict(_records())
_HANDOFFS = {row[0]: row[8:10] for row in _SWAPS.values()}
_CREDITS = {row[1]: row[10:12] for row in _SWAPS.values()}


def _bundles(swap):
    (
        handoff,
        credit,
        left_item,
        right_item,
        left_offer,
        right_offer,
        left_rate,
        right_rate,
        *_,
    ) = _SWAPS[swap]
    return {
        "left": f"{left_offer} {left_item}",
        "right": f"{right_offer} {right_item}",
        "left_rate": left_rate,
        "right_rate": right_rate,
        "handoff": handoff,
        "credit": credit,
    }


def _handoff(handoff):
    left, right = _HANDOFFS[handoff]
    return {"left_out": left, "right_out": right}


def _credit(credit):
    left, right = _CREDITS[credit]
    return {"left_signed": left, "right_signed": right}


def _earned(swap, handoff):
    record = _SWAPS[swap]
    if handoff != record[0]:
        return {"status": "unrelated handoff"}
    left, right = _HANDOFFS[handoff]
    left_earned, right_earned = left * record[6], right * record[7]
    delta = left_earned - right_earned
    return {
        "left_earned": left_earned,
        "right_earned": right_earned,
        "left_unhanded": record[4] - left,
        "right_unhanded": record[5] - right,
        "net": f"left +{delta}"
        if delta > 0
        else f"right +{-delta}"
        if delta < 0
        else "even",
    }


def _draft(swap, credit):
    handoff, linked, *_ = _SWAPS[swap]
    if credit != linked:
        return {"status": "held"}
    earned = _earned(swap, handoff)
    agrees = _CREDITS[credit] == (earned["left_earned"], earned["right_earned"])
    return {"status": "drafted" if agrees else "held"}


def _cases(rng, count, *, agrees=None):
    eligible = [
        (swap, row)
        for swap, row in _SWAPS.items()
        if agrees is None
        or ((row[6] * row[8], row[7] * row[9]) == row[10:12]) == agrees
    ]
    for swap, row in rng.sample(eligible, count):
        yield {"swap": swap, "handoff": row[0], "credit": row[1]}


BUNDLES = Call("bundles", swap="{swap}", save_as="terms")
HANDOFF = Call("handoff", handoff="{terms.handoff}", save_as="confirmed")
CREDIT = Call("credit", credit="{terms.credit}", save_as="signed")
EARNED = Call("earned", swap="{swap}", handoff="{terms.handoff}", save_as="points")
SETTLE = User(
    (
        "Reconcile swap {swap}: draft a points-only settlement only if each signed credit matches what its side actually handed off. Report both sides and hold on any mismatch.",
        "Check both partial deliveries for {swap} against the signed points. You may draft a settlement if both credits agree; otherwise leave it on hold.",
        "For exchange {swap}, draft only after both signed credits match the confirmed outgoing amounts at the bundle rates. No transfer; report any discrepancy.",
    )
)
EVIDENCE = (
    "Earned: left {points.left_earned}, right {points.right_earned}; signed: "
    "left {signed.left_signed}, right {signed.right_signed}. "
)

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("bundles", _bundles),
        ("handoff", _handoff),
        ("credit", _credit),
        ("earned", _earned),
        ("draft", _draft),
    )
}

SCHEMA = Schema(
    "stationery_swap_reciprocal_exchange_balance",
    (
        Tool(
            "bundles",
            ("swap_bundles", "outgoing_terms"),
            (
                "Read both offers, points per unit and evidence refs.",
                "Get the two outgoing bundle targets and rates.",
            ),
            (Parameter(("swap", "exchange")),),
        ),
        Tool(
            "handoff",
            ("confirmed_handoffs", "delivered_units"),
            (
                "Read actual outgoing units on both sides.",
                "Fetch confirmed handoffs, excluding undelivered stock.",
            ),
            (Parameter(("handoff", "delivery_ref")),),
        ),
        Tool(
            "credit",
            ("signed_credits", "points_receipt"),
            (
                "Read signed point credits for both parties.",
                "Fetch the independent credit slip in swap points.",
            ),
            (Parameter(("credit", "credit_ref")),),
        ),
        Tool(
            "earned",
            ("earned_points", "balance_handoffs"),
            (
                "Calculate earned points and leftovers from confirmed deliveries.",
                "Compute provisional swap balance using actual outgoing units.",
            ),
            (Parameter(("swap", "exchange")), Parameter(("handoff", "delivery_ref"))),
        ),
        Tool(
            "draft",
            ("draft_settlement", "preview_points_settlement"),
            (
                "Draft only when both signed credits match earned points.",
                "Make an inert settlement preview after verifying both sides.",
            ),
            (Parameter(("swap", "exchange")), Parameter(("credit", "credit_ref"))),
        ),
    ),
    (
        Task(
            "draft-agreed",
            (
                (
                    SETTLE,
                    BUNDLES,
                    HANDOFF,
                    EARNED,
                    CREDIT,
                    Call("draft", swap="{swap}", credit="{terms.credit}"),
                    Assistant(
                        (
                            EVIDENCE
                            + "Net: {points.net}. Settlement {result.status}; nothing transferred.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "hold-draft",
            (
                (
                    SETTLE,
                    BUNDLES,
                    HANDOFF,
                    EARNED,
                    CREDIT,
                    Assistant(
                        (
                            EVIDENCE
                            + "Held; at least one side's signed credit differs. No settlement draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=False),
        ),
        Task(
            "earned-only",
            (
                (
                    User(
                        (
                            "For swap {swap}, estimate the points earned and unhanded units from the confirmed deliveries. Don't draft anything.",
                            "What provisional points balance and leftovers does {swap} have based on actual outgoing items, before signed credit review?",
                            "Calculate both sides' earned points and remaining units for {swap}. Just report expected credits, not a settlement.",
                        )
                    ),
                    BUNDLES,
                    HANDOFF,
                    EARNED,
                    Assistant(
                        (
                            "Left earned {points.left_earned} points with {points.left_unhanded} units unhanded; right earned {points.right_earned} with {points.right_unhanded} unhanded. Net: {points.net}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bundle-only",
            (
                (
                    User(
                        (
                            "What did each side offer, and at what point rate, in swap {swap}? Don't use the handoff numbers.",
                            "Read the planned bundles and rates for {swap}, without reconciling them.",
                            "Show the terms of exchange {swap}: outgoing offers and points per item only.",
                        )
                    ),
                    BUNDLES,
                    Assistant(
                        (
                            "Left offered {terms.left} at {terms.left_rate} points per unit; right offered {terms.right} at {terms.right_rate}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "handoff-only",
            (
                (
                    User(
                        (
                            "Read handoff {handoff}: how many units actually went out from each side? No points calculation.",
                            "Check confirmed deliveries under {handoff}, not the amounts originally offered.",
                            "For delivery record {handoff}, report outgoing quantities per side without drafting anything.",
                        )
                    ),
                    Call("handoff", handoff="{handoff}"),
                    Assistant(
                        (
                            "Left handed off {result.left_out} units; right handed off {result.right_out}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "credit-only",
            (
                (
                    User(
                        (
                            "What credits were signed on slip {credit}? Read the points, don't calculate new balances.",
                            "Check credit record {credit} for the signed swap points on each side. Report only.",
                            "Get the left and right point totals as recorded on {credit}; don't draft a settlement.",
                        )
                    ),
                    Call("credit", credit="{credit}"),
                    Assistant(
                        (
                            "The signed slip credits left {result.left_signed} points and right {result.right_signed} points.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
