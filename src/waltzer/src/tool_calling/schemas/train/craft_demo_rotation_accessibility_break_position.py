"""Enumerate public queue previews under sealed spacing requirements."""

from itertools import combinations, permutations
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


GAP_MINIMA = (1, 2)
WITHHELD = "Lineup details withheld for privacy"


def _rotations():
    rng = Random(72041)
    refs = rng.sample(range(10000, 99999), 480)
    people = ("Jo", "Val", "Eli", "Noa", "Kit", "Mina", "Ara", "Tao")
    tracks = ("paper", "fiber", "clay", "ink", "bead", "print")
    for ref in refs:
        names = rng.sample(people, 4)
        first, second = rng.sample(tracks, 2)
        groups = dict(zip(names, (first, first, second, second)))
        start = rng.choice((first, second))
        fixed = rng.choice(
            (None, None, *[name for name in names if groups[name] == start])
        )
        yield (
            f"Q{ref}",
            {
                "groups": groups,
                "track_order": (start, second if start == first else first),
                "fixed": fixed,
                "pair": tuple(rng.sample(names, 2)),
                "gap": rng.choice((1, *GAP_MINIMA)),
                "rev": f"v{rng.randrange(100, 999)}",
                "seal": f"g{rng.randrange(100, 999)}",
                "posted": tuple(rng.sample(names, 4)),
                "observed": tuple(rng.sample(names, 4)),
            },
        )


ROTATIONS = dict(_rotations())


def _roster(rotation):
    row = ROTATIONS[rotation]
    return {
        "posted": " > ".join(row["posted"]),
        "roster": ", ".join(
            f"{person}/{row['groups'][person]}" for person in row["posted"]
        ),
    }


def _rotation_rule(rotation):
    row = ROTATIONS[rotation]
    first, second = row["track_order"]
    pinned = (
        f"; opener fixed to {row['fixed']}" if row["fixed"] else "; no fixed opener"
    )
    return {
        "rev": row["rev"],
        "rule": f"Alternate {first}/{second}, starting with {first}{pinned}",
    }


def _gap_receipt(rotation):
    return {"seal": ROTATIONS[rotation]["seal"]}


def _public_orders(row):
    return tuple(
        order
        for order in permutations(sorted(row["groups"]))
        if (row["fixed"] is None or order[0] == row["fixed"])
        and all(
            row["groups"][person] == row["track_order"][i % 2]
            for i, person in enumerate(order)
        )
    )


def _gap_orders(orders, pair, minimum):
    left, right = pair
    return tuple(
        order
        for order in orders
        if abs(order.index(left) - order.index(right)) - 1 >= minimum
    )


def _disclosed_orders(row, orders):
    """Release exact results only if consistent with at least two different pairs."""
    possible_pairs = {}
    for pair in combinations(sorted(row["groups"]), 2):
        for minimum in GAP_MINIMA:
            outcome = _gap_orders(orders, pair, minimum)
            possible_pairs.setdefault(outcome, set()).add(pair)

    actual = _gap_orders(orders, row["pair"], row["gap"])
    withheld_pairs = {
        pair for pairs in possible_pairs.values() if len(pairs) == 1 for pair in pairs
    }
    # The generic withheld verdict must not itself narrow the possibilities to one pair.
    if len(withheld_pairs) == 1 or len(possible_pairs[actual]) < 2:
        return None
    return actual


def _preview(rotation, rule_rev, gap_seal):
    row = ROTATIONS[rotation]
    if (rule_rev, gap_seal) != (row["rev"], row["seal"]):
        return {"public": "Preview blocked by stale references"}
    disclosed = _disclosed_orders(row, _public_orders(row))
    if disclosed is None:
        return {"public": WITHHELD}
    options = [" > ".join(order) for order in disclosed]
    if not options:
        return {"public": "No queue order satisfies all requirements"}
    prefix = "Only feasible order" if len(options) == 1 else "Equally feasible orders"
    return {"public": f"{prefix}: {'; '.join(options)}"}


def _audit(rotation, observed_order):
    order = tuple(observed_order.split(" > "))
    row = ROTATIONS[rotation]
    orders = _public_orders(row)
    if order not in orders:
        return {"public": "Observed order fails the public rotation rule"}
    disclosed = _disclosed_orders(row, orders)
    # A public audit must not reveal membership in a withheld set of lineups.
    if disclosed is None:
        return {
            "public": "Observed order follows public rotation; full verdict withheld for privacy"
        }
    valid = order in disclosed
    return {
        "public": "Observed order meets the requirements"
        if valid
        else "Observed order does not meet the requirements"
    }


def _cases(rng, count):
    for rotation in rng.sample(list(ROTATIONS), count):
        yield {
            "rotation": rotation,
            "observed": " > ".join(ROTATIONS[rotation]["observed"]),
        }


KEY = Parameter(("rotation", "queue_id"))
RULE = Call("rule", rotation="{rotation}", save_as="policy")
SEAL = Call("seal", rotation="{rotation}", save_as="receipt")

SCHEMA = Schema(
    "craft_demo_rotation_accessibility_break_position",
    (
        Tool(
            "roster",
            ("read_posted_rotation", "get_lineup_and_tracks"),
            (
                "Read the current queue and each presenter's craft track.",
                "Get posted order and track assignments.",
            ),
            (KEY,),
        ),
        Tool(
            "rule",
            ("read_alternation_rule", "get_rotation_policy"),
            (
                "Read the declared rotation rule and revision.",
                "Get the track alternation and any fixed opener.",
            ),
            (KEY,),
        ),
        Tool(
            "seal",
            ("get_gap_receipt", "read_spacing_seal"),
            (
                "Get the sealed gap reference without opening the private record.",
                "Read only the receipt for private spacing constraints.",
            ),
            (KEY,),
        ),
        Tool(
            "preview",
            ("preview_public_lineups", "find_allowed_orders"),
            (
                "Preview valid lineups using the rule revision and gap receipt; withhold identifying results.",
                "List feasible orders only when the result does not identify the private pair.",
            ),
            (
                KEY,
                Parameter(("rule_rev", "rotation_rev")),
                Parameter(("gap_seal", "private_receipt")),
            ),
        ),
        Tool(
            "audit",
            ("check_observed_lineup", "audit_display_order"),
            (
                "Audit an observed order; withhold the full verdict if it would disclose protected lineup details.",
                "Check a marquee order separated by ' > '; return only what is safe to disclose.",
            ),
            (KEY, Parameter(("observed_order", "marquee_order"))),
        ),
    ),
    (
        Task(
            "posted_order",
            (
                (
                    User(
                        (
                            "Read the posted order and track assignments for {rotation}. I don't have approval to move anyone.",
                            "For {rotation}, who's on the board now and which track is each in? Don't alter it.",
                            "Just read back the existing queue with tracks for {rotation}, not suggestions.",
                        )
                    ),
                    Call("roster", rotation="{rotation}"),
                    Assistant(("Posted order: {result.roster}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "declared_rule",
            (
                (
                    User(
                        (
                            "What public track alternation did we declare for {rotation}? Include any pinned opener.",
                            "Read just the public rotation rule for {rotation}; don't open anyone's private notes.",
                            "For {rotation}, which track leads and is there an assigned opener?",
                        )
                    ),
                    RULE,
                    Assistant(("{policy.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "sealed_receipt",
            (
                (
                    User(
                        (
                            "I need the sealed spacing receipt for {rotation}, not the private note or a preview.",
                            "Look up only the opaque gap receipt ID for {rotation}.",
                            "For {rotation}, get the spacing seal reference without opening its content.",
                        )
                    ),
                    SEAL,
                    Assistant(
                        ("Spacing receipt: {receipt.seal}. No private content opened.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "public_options",
            (
                (
                    User(
                        (
                            "For {rotation}, preview the orders that follow both rules, but withhold anything that identifies the private pair.",
                            "Draft public lineup options for {rotation}. Show ties or no fit only if safe to disclose.",
                            "Can {rotation} satisfy the declared order and sealed gap rule? Show only what can be shared without exposing the note.",
                        )
                    ),
                    RULE,
                    SEAL,
                    Call(
                        "preview",
                        rotation="{rotation}",
                        rule_rev="{policy.rev}",
                        gap_seal="{receipt.seal}",
                    ),
                    Assistant(("{result.public}. Nothing was published.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "marquee_verification",
            (
                (
                    User(
                        (
                            "The marquee for {rotation} actually reads {observed}. Does it meet both rules? Public verdict only.",
                            "Audit the order I saw on {rotation}'s display: {observed}. Don't fix it or disclose the private constraint.",
                            "For {rotation}, check this independent marquee transcription against the requirements: {observed}.",
                        )
                    ),
                    Call("audit", rotation="{rotation}", observed_order="{observed}"),
                    Assistant(("{result.public}. No change made.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("roster", _roster),
        ("rule", _rotation_rule),
        ("seal", _gap_receipt),
        ("preview", _preview),
        ("audit", _audit),
    )
}
