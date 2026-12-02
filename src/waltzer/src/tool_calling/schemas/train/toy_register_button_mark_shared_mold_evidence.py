"""Keep toy-cap outlines, printed marks and documented mold history separate."""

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

SHAPES = (
    "smooth round",
    "round with a nick",
    "round with a flat",
    "round with a trimmed rim",
    "slightly oval",
)
MARKS = ("bell", "star", "zigzag", "open ring", "bar")
OUTCOMES = ("shared", "separate", "missing", "conflict")


def _paired_values(rng, choices):
    a, alternative = rng.sample(choices, 2)
    return a, rng.choice((a, alternative))


def _fixtures():
    rng = Random(69431)
    keys = iter(rng.sample(range(10000, 99000), 2560))
    outcomes = list(OUTCOMES) * 320
    rng.shuffle(outcomes)
    outlines, prints, workshop, accessions = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in outcomes:
        pair, card = (f"{prefix}{next(keys)}" for prefix in "KC")
        outlines[pair] = _paired_values(rng, SHAPES)
        prints[pair] = _paired_values(rng, MARKS)
        a, b, alternative = (f"M{value}" for value in rng.sample(range(100, 999), 3))
        if outcome == "shared" or (
            outcome in ("missing", "conflict") and rng.randrange(2)
        ):
            b = a
        workshop_molds = (a, b)
        accession_molds = (a, b)
        if outcome == "missing":
            if rng.randrange(2):
                workshop_molds = (a, "unlisted")
            else:
                accession_molds = ("unlisted", b)
        elif outcome == "conflict":
            accession_molds = (a, alternative) if rng.randrange(2) else (alternative, b)
        workshop[pair] = (workshop_molds, card)
        accessions[card] = (pair, accession_molds)
        pools[outcome].append(pair)
    return outlines, prints, workshop, accessions, pools


OUTLINES, PRINTS, WORKSHOP, ACCESSIONS, POOLS = _fixtures()


def _comparison(values):
    a, b = values
    return {"left": a, "right": b, "comparison": "same" if a == b else "different"}


def _outline(pair):
    return _comparison(OUTLINES[pair])


def _marks(pair):
    return _comparison(PRINTS[pair])


def _workshop(pair):
    (a, b), card = WORKSHOP[pair]
    return {"left_mold": a, "right_mold": b, "card": card}


def _accession(card):
    _, (a, b) = ACCESSIONS[card]
    return {"left_mold": a, "right_mold": b}


def _record(pair, card):
    (a, b), expected = WORKSHOP[pair]
    recorded_pair, witnesses = ACCESSIONS[card]
    if (
        card != expected
        or recorded_pair != pair
        or a != b
        or a == "unlisted"
        or witnesses != (a, b)
    ):
        return {"status": "not recorded"}
    return {"saved_mold": a}


def _cases(rng, count, *, outcome=None):
    for pair in rng.sample(POOLS[outcome] if outcome else tuple(WORKSHOP), count):
        _, card = WORKSHOP[pair]
        yield {"pair": pair, "card": card}


AUDIT = User(
    (
        "For cap pair {pair}, start with the outlines, then compare printed marks and check the mold records. File a shared link only if both records support it.",
        "For {pair}, I need the outline comparison first, the print comparison next, then the workshop and intake records. Only save a shared mold with two agreeing sources.",
        "Start with physical shape and then check printed marks for {pair}. Finish by checking workshop and accession mold IDs; file a link only if they corroborate shared tooling.",
    )
)


def _audit(outcome):
    steps = [
        AUDIT,
        Call("outline", pair="{pair}", save_as="shape"),
        Call("marks", pair="{pair}", save_as="print"),
        Call("workshop", pair="{pair}", save_as="shop"),
        Call("accession", card="{shop.card}", save_as="intake"),
    ]
    if outcome == "shared":
        steps.append(Call("record", pair="{pair}", card="{shop.card}"))
    reply = (
        "Outline: {shape.comparison}. Print: {print.comparison}. "
        + {
            "shared": "Both records name mold {result.saved_mold} for both caps; I filed the link.",
            "separate": "Both records assign separate molds ({shop.left_mold} and {shop.right_mold}); no shared link filed.",
            "missing": "At least one mold entry is missing. A shared mold is unconfirmed; no link filed.",
            "conflict": "Workshop lists {shop.left_mold}/{shop.right_mold}; accession lists {intake.left_mold}/{intake.right_mold}. No mold link filed.",
        }[outcome]
    )
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


PAIR = Parameter(("pair", "cap_pair"))
CARD = Parameter(("card", "accession_ref"))
SCHEMA = Schema(
    id="toy_register_button_mark_shared_mold_evidence",
    tools=(
        Tool(
            "outline",
            ("compare_cap_outlines", "cap_profile_match"),
            ("Compare measured cap outlines.", "Read the physical-profile comparison."),
            (PAIR,),
        ),
        Tool(
            "marks",
            ("compare_printed_marks", "cap_print_match"),
            (
                "Compare the marks printed on two toy caps.",
                "Read their print comparison, not tooling history.",
            ),
            (PAIR,),
        ),
        Tool(
            "workshop",
            ("workshop_mold_log", "find_tooling_notes"),
            (
                "Read workshop mold IDs and an accession reference.",
                "Find the production tooling notes for a pair.",
            ),
            (PAIR,),
        ),
        Tool(
            "accession",
            ("read_mold_accession", "intake_tooling_card"),
            (
                "Read independent accession mold IDs.",
                "Check mold IDs recorded on the museum intake card.",
            ),
            (CARD,),
        ),
        Tool(
            "record",
            ("file_shared_mold", "save_tooling_link"),
            (
                "File a shared mold backed by both toy records.",
                "Save a corroborated mold link for a cap pair.",
            ),
            (PAIR, CARD),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in OUTCOMES),
        Task(
            "outline_only",
            (
                (
                    User(
                        (
                            "Compare just the cap shapes in {pair}.",
                            "Do the two measured profiles in {pair} match? Don't infer their mold.",
                            "For {pair}, report the physical outlines only.",
                        )
                    ),
                    Call("outline", pair="{pair}"),
                    Assistant(
                        (
                            "Left: {result.left}; right: {result.right}. The outlines are {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "print_only",
            (
                (
                    User(
                        (
                            "Are the printed marks on pair {pair} identical?",
                            "Compare what is printed on the caps in {pair}; no mold inference.",
                            "What print does each cap in {pair} carry?",
                        )
                    ),
                    Call("marks", pair="{pair}"),
                    Assistant(
                        (
                            "Left: {result.left}; right: {result.right}. The marks are {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "workshop_only",
            (
                (
                    User(
                        (
                            "What mold IDs are in the workshop log for {pair}?",
                            "Read production notes for {pair} without recording a link.",
                            "Show the tooling IDs and accession pointer for cap pair {pair}.",
                        )
                    ),
                    Call("workshop", pair="{pair}"),
                    Assistant(
                        (
                            "Left: {result.left_mold}; right: {result.right_mold}. Accession card: {result.card}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "accession_only",
            (
                (
                    User(
                        (
                            "What tooling IDs are written on intake card {card}?",
                            "Read just the museum's mold evidence in {card}.",
                            "Open accession card {card} for the two mold IDs, not a linkage decision.",
                        )
                    ),
                    Call("accession", card="{card}"),
                    Assistant(
                        ("Left: {result.left_mold}; right: {result.right_mold}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "outline": (direct_case, _outline),
    "marks": (direct_case, _marks),
    "workshop": (direct_case, _workshop),
    "accession": (direct_case, _accession),
    "record": (direct_case, _record),
}
