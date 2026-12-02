"""Enumerate hypothetical breakfast seating without booking any seats."""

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


def _pairs(text):
    return [(int(a) - 1, int(b) - 1) for a, b in text.split("/")] if text != "-" else []


def _read_rules(together, apart):
    overlap = set(map(frozenset, _pairs(together))) & set(map(frozenset, _pairs(apart)))
    return {"same": together, "different": apart, "direct_conflicts": len(overlap)}


def _load_ok(plan, caps):
    left, right = map(int, caps.split("/"))
    return plan.count("L") <= left and plan.count("R") <= right


def _mandatory_ok(plan, caps, together, apart):
    return (
        _load_ok(plan, caps)
        and all(plan[a] == plan[b] for a, b in together)
        and all(plan[a] != plan[b] for a, b in apart)
    )


def _score(plan, wishes):
    return sum(
        int(weight)
        for slot, side, weight in wishes.split("/")
        if plan[int(slot) - 1] == side
    )


def _enumerate(caps, together, apart, wishes):
    same, different = _pairs(together), _pairs(apart)
    feasible = [
        "".join(places)
        for places in product("LR", repeat=4)
        if _mandatory_ok(places, caps, same, different)
    ]
    if not feasible:
        return {"count": 0, "feasible": "-", "best": "-", "score": "none"}
    scores = [_score(plan, wishes) for plan in feasible]
    maximum = max(scores)
    return {
        "count": len(feasible),
        "feasible": "/".join(feasible),
        "best": "/".join(
            p for p, s in zip(feasible, scores, strict=True) if s == maximum
        ),
        "score": maximum,
    }


def _read_draft(card):
    return {"plan": card, "blank": card.count("?")}


def _weigh(card, wishes):
    return {
        "points": "unknown until all seats are filled"
        if "?" in card
        else _score(card, wishes)
    }


def _audit(best, card):
    if best == "-":
        return {"finding": "no assignment satisfies the mandatory rules"}
    matches = [
        plan
        for plan in best.split("/")
        if all(a == "?" or a == b for a, b in zip(card, plan))
    ]
    if not matches:
        return {"finding": "the card cannot be a best feasible assignment"}
    if "?" in card:
        return {
            "finding": "a best assignment could complete the card, but blanks prevent confirmation"
        }
    return {"finding": "the card is one of the best feasible assignments"}


def _cases(rng, count):
    pairs = ("12", "13", "14", "23", "24", "34")
    for _ in range(count):
        guests = "/".join(
            rng.sample(("Ada", "Bea", "Cal", "Dev", "Eli", "Fay", "Gus", "Ivy"), 4)
        )
        together = rng.choice(pairs)
        apart = rng.choice(pairs)
        caps = rng.choice(("1/3", "2/2", "3/1", "2/3", "3/2", "3/3"))
        first, second = rng.sample("1234", 2)
        weights = rng.choice(((1, 1), (2, 2), (1, 3), (3, 1), (2, 3)))
        wishes = f"{first}{rng.choice('LR')}{weights[0]}/{second}{rng.choice('LR')}{weights[1]}"
        card = "".join(rng.choices("LR", k=4))
        if rng.randrange(4) == 0:
            slot = rng.randrange(4)
            card = card[:slot] + "?" + card[slot + 1 :]
        yield dict(
            guests=guests,
            caps=caps,
            together=together,
            apart=apart,
            wishes=wishes,
            card=card,
        )


def _ask(evidence, *variants):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, alternate, *params):
    return Tool(
        id_, (id_, alias), (desc, alternate), tuple(Parameter(p) for p in params)
    )


SEATS = " Guest slots 1–4: {guests}; L/R capacities {caps}."
RULES = " Same-table pair {together}; different-table pair {apart}."
WISHES = " Wishes {wishes} encode guest slot, preferred L/R table, then points."
CARD = " Clerk card {card}: one L/R per guest slot; ? is blank."
PLAN = Call(
    "enumerate_seats",
    save_as="plan",
    caps="{caps}",
    together="{together}",
    apart="{apart}",
    wishes="{wishes}",
)
DRAFT = Call("read_seat_card", save_as="draft", card="{card}")
RULE_PARAMS = (("together", "companions"), ("apart", "separations"))
CARD_PARAM = ("card", "seat_draft")
WISH_PARAM = ("wishes", "soft_points")

SCHEMA = Schema(
    "breakfast_seating_companion_constraint_tradeoff",
    (
        _tool(
            "read_seating_rules",
            "inspect_pair_rules",
            "Transcribe mandatory pairs and flag direct conflicts.",
            "Read companion and separation pairs without seating guests.",
            *RULE_PARAMS,
        ),
        _tool(
            "enumerate_seats",
            "rank_breakfast_assignments",
            "List feasible assignments and flag all top-scoring ones.",
            "Check hard capacities and pairs before maximizing wish points.",
            ("caps", "table_limits"),
            *RULE_PARAMS,
            WISH_PARAM,
        ),
        _tool(
            "read_seat_card",
            "inspect_clerk_seats",
            "Read a clerk card and count empty slots.",
            "Transcribe the draft, keeping unknown seats blank.",
            CARD_PARAM,
        ),
        _tool(
            "score_seat_card",
            "tally_wish_points",
            "Total soft points on a complete card without checking hard rules.",
            "Score the given assignment only, not its feasibility.",
            CARD_PARAM,
            WISH_PARAM,
        ),
        _tool(
            "check_seat_card",
            "audit_best_seating",
            "Compare an independent card with the optimal assignment list.",
            "Check whether the card matches or can complete to a top assignment.",
            ("best", "optimal_codes"),
            CARD_PARAM,
        ),
    ),
    (
        Task(
            "plan",
            (
                (
                    _ask(
                        SEATS + RULES + WISHES,
                        "List feasible seatings and give all best ties, not a booking.",
                        "Enumerate legal table assignments and flag which maximize the soft score after enforcing both mandatory pairs.",
                        "For this paper exercise, give every feasible assignment and which ones share the best score.",
                    ),
                    PLAN,
                    Assistant(
                        (
                            "Feasible assignments: {plan.count} ({plan.feasible}). Top score: {plan.score}; top codes: {plan.best}. Codes use guest slot order; a dash means none. No seats booked.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rules",
            (
                (
                    _ask(
                        SEATS + RULES,
                        "Do not seat anyone yet. Check what the mandatory pairs actually say.",
                        "Read the pair rules back and flag if the exact same pair has opposing instructions.",
                        "Before making any assignments, tell me which pairs are mandatory and whether they directly conflict.",
                    ),
                    Call("read_seating_rules", together="{together}", apart="{apart}"),
                    Assistant(
                        (
                            "Same table: {result.same}; different tables: {result.different}. Direct conflicts: {result.direct_conflicts}. No assignment made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "transcribe",
            (
                (
                    _ask(
                        CARD,
                        "Read the clerk card, keeping any blanks. Don’t fill anything in.",
                        "Which table codes did the clerk write down, and how many slots are empty?",
                        "Transcribe the existing card only; I want its codes and the blank count.",
                    ),
                    DRAFT,
                    Assistant(("Card: {draft.plan}; blank slots: {draft.blank}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "score_only",
            (
                (
                    _ask(
                        CARD + WISHES,
                        "How many preference points does this card earn? Skip legality checks.",
                        "Score this one proposed card, without suggesting a different plan.",
                        "Tally just the soft wishes on the clerk card if it is complete.",
                    ),
                    Call("score_seat_card", card="{card}", wishes="{wishes}"),
                    Assistant(
                        (
                            "Soft points: {result.points}. That is not a check of the mandatory rules.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    _ask(
                        SEATS + RULES + WISHES + CARD,
                        "Find the optimal codes and check the clerk card against them without booking.",
                        "Does the clerk card fit any top feasible seating? Compute the best options before checking it.",
                        "Audit this separate draft against the best legal assignments, leaving blanks untouched.",
                    ),
                    PLAN,
                    DRAFT,
                    Call(
                        "check_seat_card",
                        save_as="audit",
                        best="{plan.best}",
                        card="{draft.plan}",
                    ),
                    Assistant(
                        (
                            "Top feasible codes: {plan.best}. Audit: {audit.finding}. No seats booked.",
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
    "read_seating_rules": (direct_case, _read_rules),
    "enumerate_seats": (direct_case, _enumerate),
    "read_seat_card": (direct_case, _read_draft),
    "score_seat_card": (direct_case, _weigh),
    "check_seat_card": (direct_case, _audit),
}
