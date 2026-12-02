"""Interpret a paper overprint against its edition key and reverse annotation."""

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


KEYS = {
    "Winter": {"dot": "paper review", "bar": "paper issue"},
    "Spring": {"dot": "paper issue", "bar": "paper review"},
    "Autumn": {"ring": "paper review", "dot": "paper issue"},
}


def _archive():
    rng = Random(614929)
    cards, backs = {}, {}
    numbers = iter(rng.sample(range(1000, 9999), 720))
    for _ in range(360):
        card, slip = f"C{next(numbers)}", f"R{next(numbers)}"
        edition = rng.choice(tuple(KEYS))
        mark = rng.choice(tuple(KEYS[edition]))
        role = KEYS[edition][mark]
        month = rng.randrange(1, 13)
        day = rng.randrange(2, 24)
        date = f"{month:02d}-{day:02d}"
        show = f"{month:02d}-{day + rng.randrange(2, 5):02d}"
        reverse_role, reverse_day = role, day
        discrepancy = rng.choice(("none", "none", "role", "date", "both"))
        if discrepancy in ("role", "both"):
            reverse_role = "paper issue" if role == "paper review" else "paper review"
        if discrepancy in ("date", "both"):
            reverse_day += rng.choice((-1, 1))
        cards[card] = (
            edition,
            mark,
            date,
            show,
            slip,
            rng.choice(("crease", "trim", "ink rub", "intact")),
        )
        backs[slip] = {
            "role": reverse_role,
            "stamp_date": f"{month:02d}-{reverse_day:02d}",
            "printed_show": show,
        }
    return cards, backs


CARDS, BACKS = _archive()


def _face(card):
    edition, mark, date, _, slip, _ = CARDS[card]
    return {"edition": edition, "mark": mark, "stamp_date": date, "reverse_ref": slip}


def _key(edition, mark):
    return KEYS[edition][mark]


def _reverse(ref):
    return BACKS[ref]


def _show_date(card):
    return CARDS[card][3]


def _condition(card):
    return CARDS[card][5]


def _agrees(card):
    edition, mark, date, _, slip, _ = CARDS[card]
    back = BACKS[slip]
    return (KEYS[edition][mark], date) == (back["role"], back["stamp_date"])


def _cases(rng, count, agrees=None):
    pool = tuple(card for card in CARDS if agrees is None or _agrees(card) == agrees)
    for _ in range(count):
        card = rng.choice(pool)
        edition, mark, _, _, slip, _ = CARDS[card]
        yield {"card": card, "edition": edition, "mark": mark, "ref": slip}


CARD = Parameter(("card", "accession"))
FACE = Call("face", card="{card}")
KEY = Call("key", edition="{edition}", mark="{mark}")
AUDIT = (
    User(
        (
            "Check card {card}'s overprint against its edition key and reverse note. Keep the printed show date separate.",
            "On {card}, do the key and back agree on what the stamp date means and when it was? Give the printed show date separately.",
            "Reconcile {card}'s front stamp with the edition legend and reverse annotation, without treating either as the show date.",
        )
    ),
    Call("face", card="{card}", save_as="front"),
    Call("key", edition="{front.edition}", mark="{front.mark}", save_as="meaning"),
    Call("reverse", ref="{front.reverse_ref}", save_as="back"),
)

SCHEMA = Schema(
    id="planetarium_showcard_overprint_evidence_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "face",
            ("read_overprint", "inspect_stamp"),
            (
                "Read a card's front stamp and reverse reference.",
                "Find the edition and overprint on a card.",
            ),
            (CARD,),
        ),
        Tool(
            "key",
            ("look_up_mark", "read_edition_key"),
            (
                "Interpret a mark for an edition.",
                "Read the edition legend entry for a stamp.",
            ),
            (Parameter(("edition", "printing")), Parameter(("mark", "symbol"))),
        ),
        Tool(
            "reverse",
            ("read_reverse_note", "open_back_slip"),
            (
                "Read the independent back annotation by reference.",
                "Transcribe a referenced reverse note.",
            ),
            (Parameter(("ref", "reverse_ref")),),
        ),
        Tool(
            "show_date",
            ("read_show_line", "transcribe_show_date"),
            (
                "Read the original printed show date, not a schedule.",
                "Transcribe the performance date line on paper.",
            ),
            (CARD,),
        ),
        Tool(
            "condition",
            ("read_card_condition", "inspect_paper_edge"),
            (
                "Read the paper edge condition survey.",
                "Look up physical damage or intact edges.",
            ),
            (CARD,),
        ),
    ),
    tasks=(
        Task(
            "front_transcription",
            (
                (
                    User(
                        (
                            "Copy the front overprint on {card}, no interpretation.",
                            "What stamp and date are on the face of {card}?",
                            "I only need the edition and raw stamp on {card}.",
                        )
                    ),
                    FACE,
                    Assistant(
                        (
                            "{result.edition} edition: {result.mark}, {result.stamp_date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_legend",
            (
                (
                    User(
                        (
                            "What did a {mark} mean in the {edition} edition?",
                            "Give me the {edition} key entry for {mark}.",
                            "Read the meaning of the {mark} stamp from the {edition} legend.",
                        )
                    ),
                    KEY,
                    Assistant(("In {edition}, {mark} means {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reverse_transcription",
            (
                (
                    User(
                        (
                            "Transcribe the dates and their roles on reverse slip {ref}.",
                            "What does back annotation {ref} say about each date?",
                            "Read the independent back note {ref}; don't interpret the front.",
                        )
                    ),
                    Call("reverse", ref="{ref}"),
                    Assistant(
                        (
                            "Back note: {result.role} {result.stamp_date}; printed show {result.printed_show}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_date",
            (
                (
                    User(
                        (
                            "What date is on the original show line of {card}, not the stamp?",
                            "Read the show's printed date from {card} only.",
                            "I want the date printed for the performance on {card}, not when the paper was processed.",
                        )
                    ),
                    Call("show_date", card="{card}"),
                    Assistant(("The card prints {result} as the show date.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "edge_survey",
            (
                (
                    User(
                        (
                            "Is the edge of {card} damaged or intact?",
                            "What did the paper survey note on {card}?",
                            "Check the condition of {card}, not the meaning of the ink mark.",
                        )
                    ),
                    Call("condition", card="{card}"),
                    Assistant(("Edge survey: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "overprint_corroborated",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "The key and reverse agree: {meaning}, {front.stamp_date}. Printed show: {back.printed_show}.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "overprint_unresolved",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "The stamp evidence disagrees: key and face give {meaning}, {front.stamp_date}; back gives {back.role}, {back.stamp_date}. Don't confirm the stamp. Printed show: {back.printed_show}.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=False),
        ),
    ),
)

SIMULATIONS = {
    "face": (direct_case, _face),
    "key": (direct_case, _key),
    "reverse": (direct_case, _reverse),
    "show_date": (direct_case, _show_date),
    "condition": (direct_case, _condition),
}
