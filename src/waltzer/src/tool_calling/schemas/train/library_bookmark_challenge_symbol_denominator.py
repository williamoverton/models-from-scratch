"""Use edition-specific print legends to classify fictional anonymous bookmark marks."""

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


def _catalog():
    rng = Random(511703)
    symbols = ("star", "ring", "leaf", "kite", "moon", "dot", "bell")
    editions = {}
    for ref in rng.sample(range(110, 990), 32):
        required = rng.sample(symbols, 2)
        optional = rng.choice([symbol for symbol in symbols if symbol not in required])
        editions[f"E{ref}"] = (
            {symbol: rng.randrange(2, 7) for symbol in required},
            optional,
        )
    cards = {}
    pools = {
        kind: [] for kind in ("agrees", "differs", "unknown", "ambiguous", "missing")
    }
    outcomes = list(pools) * 192
    rng.shuffle(outcomes)
    refs = rng.sample(range(10000, 99000), len(outcomes))
    for ref, kind in zip(refs, outcomes, strict=True):
        edition = rng.choice(tuple(editions))
        required, optional = editions[edition]
        marks = {
            symbol: rng.randrange(capacity + 1) for symbol, capacity in required.items()
        }
        marks[optional] = rng.randrange(1, 5)
        if kind == "ambiguous":
            alternative = rng.choice(tuple(required))
            marks[alternative] = min(marks[alternative], required[alternative] - 1)
        required_seen = sum(marks[symbol] for symbol in required)
        optional_seen = marks[optional]
        unknown = ""
        if kind == "unknown":
            unknown = rng.choice([symbol for symbol in symbols if symbol not in marks])
            marks[unknown] = rng.randrange(1, 4)
        if kind == "ambiguous":
            unknown = f"{alternative} or {optional}"
            marks[optional] -= 1
            marks[unknown] = 1
        if kind == "missing":
            del marks[rng.choice(tuple(required))]
        hand_required, hand_optional = required_seen, optional_seen
        if kind == "differs":
            if rng.randrange(2):
                hand_required += 1 if required_seen < sum(required.values()) else -1
            else:
                hand_optional += 1
        card = f"C{ref}"
        cards[card] = (edition, marks, hand_required, hand_optional, unknown)
        pools[kind].append(card)
    return editions, cards, pools


EDITIONS, CARDS, POOLS = _catalog()


def _witness(card):
    edition, marks, *_ = CARDS[card]
    return {"edition": edition, "witnessed_by_symbol": marks}


def _legend(edition):
    required, optional = EDITIONS[edition]
    return {"required_box_capacity": required, "optional": optional}


def _binding(card):
    return {"edition": CARDS[card][0]}


def _hand_count(card):
    _, _, required, optional, *_ = CARDS[card]
    return {"required": required, "optional": optional}


def _coverage(card):
    edition, marks, *_ = CARDS[card]
    required, optional = EDITIONS[edition]
    missing = sorted((required.keys() | {optional}) - marks.keys())
    return {
        "missing_rows": ", ".join(missing) or "none",
        "meaning": "Absent observation rows are not zeros.",
    }


def _cases(rng, count, *, kind=None):
    for card in rng.sample(POOLS[kind] if kind else tuple(CARDS), count):
        edition, marks, _, _, unknown = CARDS[card]
        capacities, optional = EDITIONS[edition]
        missing = ", ".join(sorted(capacities.keys() - marks.keys()))
        yield dict(
            card=card,
            edition=edition,
            required=sum(marks.get(symbol, 0) for symbol in capacities),
            optional=marks[optional],
            denominator=sum(capacities.values()),
            unknown=unknown,
            missing=missing,
        )


AUDIT = User(
    (
        "For {card}, count witnessed required and optional marks separately. Use its edition's required boxes as the denominator and check against the hand count if classifiable.",
        "Audit {card}: required marks over required boxes, optional marks separately. Compare to the hand count only if the witness rows classify fully.",
        "What fraction of required boxes is witnessed on {card}, and how many optional marks? Cross-check with the hand tally if the edition and rows settle the counts.",
    )
)
FINDINGS = {
    "agrees": "Witnessed: {required}/{denominator} required and {optional} optional. Both observed counts match the independent hand tally.",
    "differs": "Witnessed: {required}/{denominator} required and {optional} optional. The independent hand tally reports {hand.required} required and {hand.optional} optional, so it disagrees.",
    "unknown": "I can classify {required}/{denominator} required and {optional} optional marks, but {unknown} isn't in the legend. I can't verify the complete tally.",
    "ambiguous": "The clear marks give {required}/{denominator} required and {optional} optional. One mark could be {unknown}, which changes the split, so I can't verify both totals.",
    "missing": "The known rows give at least {required}/{denominator} required and {optional} optional. The {missing} witness row is absent, not zero, so the required count can't be verified.",
}


def _audit(kind):
    hand = (
        (Call("hand", save_as="hand", card="{card}"),)
        if kind in ("agrees", "differs")
        else ()
    )
    return Task(
        kind,
        (
            (
                AUDIT,
                Call("witness", save_as="marks", card="{card}"),
                Call("legend", edition="{marks.edition}"),
                *hand,
                Assistant((FINDINGS[kind],)),
            ),
        ),
        partial(_cases, kind=kind),
    )


def _lookup(tool, prompts, reply, **argument):
    return Task(
        tool, ((User(prompts), Call(tool, **argument), Assistant((reply,))),), _cases
    )


CARD = Parameter(("card", "sheet_ref"))
EDITION = Parameter(("edition", "print_code"))
SCHEMA = Schema(
    "library_bookmark_challenge_symbol_denominator",
    (
        Tool(
            "witness",
            ("witnessed_marks", "read_symbol_rows"),
            (
                "Read witnessed symbol counts and edition. Absent rows are unknown, not zero.",
                "Get observed mark rows plus print code; only explicit zeros are zero.",
            ),
            (CARD,),
        ),
        Tool(
            "legend",
            ("edition_legend", "read_print_key"),
            (
                "Read required box capacities and optional symbol by edition.",
                "Get the edition-specific key for required boxes and optional marks.",
            ),
            (EDITION,),
        ),
        Tool(
            "binding",
            ("card_edition", "find_print_code"),
            (
                "Look up the print edition without reading marks.",
                "Identify which edition a witness card belongs to.",
            ),
            (CARD,),
        ),
        Tool(
            "hand",
            ("read_hand_tally", "counter_sheet"),
            (
                "Read the separately recorded hand-count totals.",
                "Get independent required and optional counts, not witness rows.",
            ),
            (CARD,),
        ),
        Tool(
            "coverage",
            ("missing_witness_rows", "row_coverage"),
            (
                "Identify expected witness rows that were not captured.",
                "Check for omissions in witness acquisition, not symbol meanings.",
            ),
            (CARD,),
        ),
    ),
    (
        *(_audit(kind) for kind in FINDINGS),
        _lookup(
            "legend",
            (
                "Show the symbol key for printing {edition}.",
                "Which symbols count as required or optional in edition {edition}?",
                "Read {edition}'s legend and required box quantities.",
            ),
            "Required capacities: {result.required_box_capacity}. Optional: {result.optional}.",
            edition="{edition}",
        ),
        _lookup(
            "binding",
            (
                "Which edition is {card}? No counts needed.",
                "Look up the print code on {card}.",
                "Identify {card}'s edition without reading the marks.",
            ),
            "The print edition is {result.edition}.",
            card="{card}",
        ),
        _lookup(
            "hand",
            (
                "What did the hand counter record for {card}?",
                "Give me the two separately written hand tallies on {card}.",
                "Read the independent required and optional totals for {card} without auditing them.",
            ),
            "Recorded hand tally: {result.required} required, {result.optional} optional.",
            card="{card}",
        ),
        _lookup(
            "coverage",
            (
                "Which witness rows are absent for {card}?",
                "Check whether {card}'s capture omitted any expected symbol rows.",
                "For {card}, list missing observations rather than filling them with zeroes.",
            ),
            "Missing rows: {result.missing_rows}. {result.meaning}",
            card="{card}",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "witness": (direct_case, _witness),
    "legend": (direct_case, _legend),
    "binding": (direct_case, _binding),
    "hand": (direct_case, _hand_count),
    "coverage": (direct_case, _coverage),
}
