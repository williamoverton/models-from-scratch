"""Bound opponents' win rates in a fictional, non-wagering board league."""

from fractions import Fraction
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


RULES = {
    "skip": "Byes add no opponent or slot.",
    "half": "Each bye adds a .500 opponent and one slot.",
    "zero": "Each bye adds a .000 opponent and one slot.",
}


def _rounds():
    rng = Random(402401)
    for ref in rng.sample(range(1000, 9999), 240):
        left, right = rng.sample(("Elm", "Kite", "Moth", "Loom", "Fern", "Reed"), 2)
        played = [rng.randint(0, 5) for _ in range(2)]
        records = tuple((rng.randint(0, n), n) for n in played)
        cards = {
            club: (
                tuple(i for i in range(2) if rng.choice((True, False))),
                rng.randint(0, 2),
            )
            for club in (left, right)
        }
        pending, mode = rng.randint(0, 2), rng.choice(tuple(RULES))
        # The filed worksheet has its own imported counts and handbook setting.
        filed_mode = mode if rng.randrange(3) else rng.choice(tuple(RULES))
        filed = {
            club: _bye_tally(
                filed_mode, byes if rng.randrange(4) else rng.randint(0, 2)
            )
            for club, (_, byes) in cards.items()
        }
        yield f"R{ref}", (cards, records, pending, mode, filed)


def _bye_terms(mode, count):
    if mode not in RULES:
        raise ValueError(f"unknown bye rule: {mode}")
    return (
        Fraction(count, 2) if mode == "half" else Fraction(0),
        count if mode != "skip" else 0,
    )


def _bye_tally(mode, count):
    credit, slots = _bye_terms(mode, count)
    return f"{credit} credit, {slots} slots"


ROUNDS = dict(_rounds())


def _rule(round):
    mode = ROUNDS[round][3]
    return {
        "rule": mode,
        "text": RULES[mode] + " Use wins/max(1, games); average over max(1, slots).",
    }


def _card(round):
    cards, records, pending, _, _ = ROUNDS[round]
    slates = "; ".join(
        f"{club}: {','.join('XY'[i] for i in ids) or 'none'}, {byes} byes"
        for club, (ids, byes) in cards.items()
    )
    rates = ", ".join(
        f"{name} {w}/{g}" for name, (w, g) in zip("XY", records, strict=True)
    )
    return {
        "card": f"{slates}; opponent W/G: {rates}; {pending} X–Y games still to decide (no draws)."
    }


def _values(round, club, rule):
    cards, records, pending, _, _ = ROUNDS[round]
    ids, byes = cards[club]
    credit, slots = _bye_terms(rule, byes)
    return [
        (
            credit
            + sum(
                Fraction(records[i][0] + wins[i], max(1, records[i][1] + pending))
                for i in ids
            )
        )
        / max(1, slots + len(ids))
        for wins in ((x, pending - x) for x in range(pending + 1))
    ]


def _bounds(round, club, rule):
    values = _values(round, club, rule)
    credit, slots = _bye_terms(rule, ROUNDS[round][0][club][1])
    return {
        "range": f"{min(values)} to {max(values)}",
        "bye": f"{credit} credit, {slots} slots",
    }


def _order(round, rule):
    left, right = ROUNDS[round][0]
    pairs = list(
        zip(_values(round, left, rule), _values(round, right, rule), strict=True)
    )
    possible = [
        text
        for sign, text in ((1, f"{left} ahead"), (0, "tie"), (-1, f"{right} ahead"))
        if any((a > b) - (a < b) == sign for a, b in pairs)
    ]
    return {"possible": "; ".join(possible)}


def _check(round, club, credit_slots):
    filed = ROUNDS[round][4][club]
    return {"filed": filed, "finding": "agrees" if filed == credit_slots else "differs"}


def _cases(rng, count):
    for ref in rng.sample(tuple(ROUNDS), count):
        yield {"round": ref, "club": rng.choice(tuple(ROUNDS[ref][0]))}


ROUND = Parameter(("round", "slate"))
CLUB = Parameter(("club", "team"))
RULE = Parameter(("rule", "bye_mode"))
READ = Call("rule", round="{round}", save_as="handbook")
BOUND = Call("bounds", round="{round}", club="{club}", rule="{handbook.rule}")

SCHEMA = Schema(
    "board_league_bye_opponent_strength_bounds",
    tools=(
        Tool(
            "rule",
            ("bye_handbook", "strength_rule"),
            ("Read the round's bye rule.", "Look up how byes count."),
            (ROUND,),
        ),
        Tool(
            "card",
            ("opponent_card", "round_inputs"),
            ("Read slates and opponent W/G.", "List opponents, byes and open games."),
            (ROUND,),
        ),
        Tool(
            "bounds",
            ("strength_bounds", "opponent_interval"),
            (
                "Bound club strength: skip=no slot, half=.500 slot, zero=.000 slot.",
                "Compute strength range and bye credit; use skip (omit), half (.500), or zero (.000).",
            ),
            (ROUND, CLUB, RULE),
        ),
        Tool(
            "order",
            ("possible_tiebreaks", "strength_order"),
            (
                "Find possible orders: skip=no slot, half=.500 slot, zero=.000 slot.",
                "Compare across shared outcomes using skip (omit), half (.500), or zero (.000).",
            ),
            (ROUND, RULE),
        ),
        Tool(
            "check",
            ("audit_bye_tally", "compare_filed_byes"),
            (
                "Compare expected bye credit and slots to the filed tally.",
                "Check a supplied bye tally against the filing.",
            ),
            (ROUND, CLUB, Parameter(("credit_slots", "expected_byes"))),
        ),
    ),
    tasks=(
        Task(
            "read_rule",
            (
                (
                    User(
                        (
                            "How does {round} count byes for opponent strength?",
                            "Show the bye provision for {round}.",
                            "What's the handbook's strength formula for {round}?",
                        )
                    ),
                    READ,
                    Assistant(("{handbook.text}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_card",
            (
                (
                    User(
                        (
                            "Which opponents and open games feed {round}?",
                            "Show the raw strength card for {round}, not a projection.",
                            "Can I see the W/G inputs and bye counts for {round}?",
                        )
                    ),
                    Call("card", round="{round}"),
                    Assistant(("{result.card}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "bound",
            (
                (
                    User(
                        (
                            "Bound {club}'s strength in {round} under its handbook.",
                            "For {club} in {round}, give best and worst opponent strength including bye credit.",
                            "Use {round}'s own rule for {club}'s strength range.",
                        )
                    ),
                    READ,
                    BOUND,
                    Assistant(
                        ("{club}: {result.range}; bye contribution: {result.bye}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "alternative_rule",
            (
                (
                    User(
                        (
                            "Recalculate {club}'s strength bounds for {round} with each bye counting as a .500 opponent and one slot.",
                            "What range would {club} have in {round} if a bye added half a point and one opponent slot?",
                            "For {round}, model {club}'s bounds with the hypothetical rule: byes supply one .500 slot each.",
                        )
                    ),
                    Call("bounds", round="{round}", club="{club}", rule="half"),
                    Assistant(
                        (
                            "Under the half-credit rule: {result.range}; byes add {result.bye}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "order",
            (
                (
                    User(
                        (
                            "Can either club lead or tie in {round} on opponent strength?",
                            "Use the official bye rule and give every possible relative strength order in {round}.",
                            "Which strength tiebreak outcomes can {round} still produce? Keep possible ties.",
                        )
                    ),
                    READ,
                    Call("order", round="{round}", rule="{handbook.rule}"),
                    Assistant(("Possible: {result.possible}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "await_rule_choice",
            (
                (
                    User(
                        (
                            "I haven't chosen a replacement bye rule for {round}. Before any recalculation, show the current one.",
                            "Don't guess a new rule for {round}; read the current bye treatment first.",
                            "Start with the existing bye rule for {round}. I'll specify what to model later.",
                        )
                    ),
                    READ,
                    Assistant(
                        ("Current rule: {handbook.text} No alternative calculated.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_check",
            (
                (
                    User(
                        (
                            "{club} in {round}: my worksheet says {expected}. Compare that to the filing without changing it.",
                            "Check my {expected} bye tally for {club} in {round} against what's filed.",
                            "Does the {round} filing for {club} match {expected}? Read only.",
                        )
                    ),
                    Call(
                        "check",
                        round="{round}",
                        club="{club}",
                        credit_slots="{expected}",
                    ),
                    Assistant(("The filing has {result.filed}; it {result.finding}.",)),
                ),
            ),
            lambda rng, count: (
                {
                    **c,
                    "expected": _bye_tally(
                        ROUNDS[c["round"]][3], ROUNDS[c["round"]][0][c["club"]][1]
                    ),
                }
                for c in _cases(rng, count)
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("rule", _rule),
        ("card", _card),
        ("bounds", _bounds),
        ("order", _order),
        ("check", _check),
    )
}
