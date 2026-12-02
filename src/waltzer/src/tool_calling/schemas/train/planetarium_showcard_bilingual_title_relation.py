"""Distinguish translated show titles from neighboring program titles."""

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


TITLES = (
    ("Night Sky", "Ciel nocturne", "English / French"),
    ("Red Moon", "Lune rouge", "English / French"),
    ("Ocean of Stars", "Océan d'étoiles", "English / French"),
    ("The Milky Way", "La Vía Láctea", "English / Spanish"),
    ("Sky at Dawn", "Cielo al alba", "English / Spanish"),
    ("Moon of Ice", "Luna de hielo", "English / Spanish"),
)
BLOCKS = {
    "translation": "one shared show block",
    "distinct": "two separate show blocks",
}


def _archive():
    rng = Random(852381)
    cards, proofs, layouts = {}, {}, {}
    numbers = iter(rng.sample(range(1000, 9999), 1080))
    for _ in range(360):
        card, proof, plate = (
            f"C{next(numbers)}",
            f"P{next(numbers)}",
            f"L{next(numbers)}",
        )
        first, second, languages = rng.choice(TITLES)
        relation, other_relation = rng.sample(tuple(BLOCKS), 2)
        defect = rng.choice(("none", "none", "wrong pair", "layout conflict"))
        other_titles = [
            title
            for _, title, locale in TITLES
            if title != second and locale == languages
        ]
        proof_second = rng.choice(other_titles) if defect == "wrong pair" else second
        cards[card] = {
            "first": first,
            "second": second,
            "proof": proof,
            "plate": plate,
            "languages": languages,
        }
        proofs[proof] = {"first": first, "second": proof_second, "relation": relation}
        layouts[plate] = BLOCKS[
            other_relation if defect == "layout conflict" else relation
        ]
    return cards, proofs, layouts


CARDS, PROOFS, LAYOUTS = _archive()


def _read_titles(card):
    return {key: CARDS[card][key] for key in ("first", "second", "proof", "plate")}


def _read_proof(proof):
    return PROOFS[proof]


def _read_layout(plate):
    return LAYOUTS[plate]


def _read_language_labels(card):
    return CARDS[card]["languages"]


def _assessment(card):
    front = CARDS[card]
    proof = PROOFS[front["proof"]]
    if (front["first"], front["second"]) != (proof["first"], proof["second"]):
        return "wrong pair"
    if LAYOUTS[front["plate"]] != BLOCKS[proof["relation"]]:
        return "layout conflict"
    return proof["relation"]


def _file(card, relation):
    if relation not in BLOCKS or _assessment(card) != relation:
        return "No title relation filed."
    if relation == "translation":
        return "Filed as translated titles for one show."
    return "Filed as titles of two distinct shows."


def _cases(rng, count, assessment=None):
    pool = tuple(
        card for card in CARDS if assessment is None or _assessment(card) == assessment
    )
    for _ in range(count):
        card = rng.choice(pool)
        yield {
            "card": card,
            "proof": CARDS[card]["proof"],
            "plate": CARDS[card]["plate"],
        }


CARD = Parameter(("card", "accession"))
ASSESS = (
    User(
        (
            "File the title relation for {card} only if the exact pair in the proof agrees with the independent layout survey.",
            "On {card}, are the titles translations or separate shows? Record it only if the proof names both and the layout backs it up.",
            "Check {card}'s editorial proof and plate layout for the two titles. File their relation only on exact, agreeing evidence.",
        )
    ),
    Call("titles", card="{card}", save_as="front"),
    Call("proof", proof="{front.proof}", save_as="edit"),
    Call("layout", plate="{front.plate}", save_as="blocks"),
)
FILE = Call("file", card="{card}", relation="{edit.relation}")

SCHEMA = Schema(
    id="planetarium_showcard_bilingual_title_relation",
    offer_all_tools=True,
    tools=(
        Tool(
            "titles",
            ("read_card_titles", "find_title_sources"),
            (
                "Read titles and source references from a card.",
                "Transcribe the title pair and proof and plate references.",
            ),
            (CARD,),
        ),
        Tool(
            "proof",
            ("read_title_proof", "open_editor_note"),
            (
                "Read the exact titles and declared relation in a proof.",
                "Look up the editorial title-pair decision.",
            ),
            (Parameter(("proof", "editor_ref")),),
        ),
        Tool(
            "layout",
            ("read_plate_layout", "open_block_survey"),
            (
                "Read independent title placement on a plate.",
                "Check whether the plate puts the titles in shared or separate show blocks.",
            ),
            (Parameter(("plate", "plate_ref")),),
        ),
        Tool(
            "languages",
            ("read_language_labels", "transcribe_locale_tags"),
            (
                "Read the language labels on a card.",
                "Transcribe language tags without inferring a title relation.",
            ),
            (CARD,),
        ),
        Tool(
            "file",
            ("file_title_relation", "record_title_pair"),
            (
                "File a corroborated relation in the paper catalog.",
                "Record a verified translation or distinct-show pair.",
            ),
            (CARD, Parameter(("relation", "title_relation"))),
        ),
    ),
    tasks=(
        Task(
            "titles_verbatim",
            (
                (
                    User(
                        (
                            "Transcribe the two titles on {card}, no interpretation.",
                            "What are the exact show titles printed on {card}?",
                            "Copy both headings from {card} as printed.",
                        )
                    ),
                    Call("titles", card="{card}"),
                    Assistant(("“{result.first}” and “{result.second}”.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_verbatim",
            (
                (
                    User(
                        (
                            "What titles and relation are written in proof {proof}?",
                            "Read the editorial decision in {proof} exactly as filed.",
                            "Give me the pair and its relation from proof {proof} only.",
                        )
                    ),
                    Call("proof", proof="{proof}"),
                    Assistant(
                        (
                            "The proof labels “{result.first}” and “{result.second}” as {result.relation}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "plate_blocks",
            (
                (
                    User(
                        (
                            "How are the two titles grouped on plate {plate}?",
                            "Read the layout survey for {plate}; don't assign a title relation.",
                            "Does {plate} put the titles together or in separate show blocks?",
                        )
                    ),
                    Call("layout", plate="{plate}"),
                    Assistant(("The layout survey shows {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "language_labels",
            (
                (
                    User(
                        (
                            "Read the language labels of {card}, without classifying the titles.",
                            "What languages are explicitly tagged on {card}?",
                            "Copy the language tags from {card} only.",
                        )
                    ),
                    Call("languages", card="{card}"),
                    Assistant(("Language labels: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verified_translation",
            (
                ASSESS
                + (
                    FILE,
                    Assistant(
                        (
                            "The proof names both titles and the layout has one show block. {result}",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="translation"),
        ),
        Task(
            "verified_distinct",
            (
                ASSESS
                + (
                    FILE,
                    Assistant(
                        (
                            "The proof names both titles as distinct and the layout separates them. {result}",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="distinct"),
        ),
        Task(
            "nonmatching_proof",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "Nothing filed. The proof's second title is “{edit.second}”, not “{front.second}”.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="wrong pair"),
        ),
        Task(
            "layout_conflict",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "Nothing filed. The proof says {edit.relation}, but the layout shows {blocks}.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="layout conflict"),
        ),
    ),
)

SIMULATIONS = {
    "titles": (direct_case, _read_titles),
    "proof": (direct_case, _read_proof),
    "layout": (direct_case, _read_layout),
    "languages": (direct_case, _read_language_labels),
    "file": (direct_case, _file),
}
