"""A box beside a toy does not establish its original packaging."""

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


def _build():
    rng = Random(74633)
    refs = iter(
        f"{n:07x}" for n in rng.sample(range(0x1000000, 0x10000000), 220 * 6 * 6)
    )
    displays, files, conditions, cards, by_proof = {}, {}, {}, {}, {}
    pools = {
        key: []
        for key in (
            "ready",
            "empty",
            "unverified",
            "other_toy",
            "other_box",
            "replacement",
        )
    }
    for outcome, pool in pools.items():
        for _ in range(220):
            exhibit, toy, box, other_toy, other_box, proof = (
                next(refs) for _ in range(6)
            )
            displays[exhibit] = {"toy": toy, "box": None if outcome == "empty" else box}
            files[exhibit] = {
                "record": proof,
                "toy": other_toy if outcome == "other_toy" else toy,
                "box": other_box if outcome == "other_box" else box,
                "status": "unverified" if outcome == "unverified" else "verified",
                "relation": "replacement" if outcome == "replacement" else "original",
            }
            by_proof[proof] = files[exhibit]
            conditions[exhibit] = {
                "note": (
                    "no box present"
                    if outcome == "empty"
                    else rng.choice(
                        (
                            "paper loss at one corner",
                            "light surface wear",
                            "one split seam",
                            "no visible damage",
                        )
                    )
                )
            }
            cards[exhibit] = {
                "copy": rng.choice(
                    (
                        "Box shown for context",
                        "Packaging on display",
                        "From the toy collection",
                        "Box design example",
                    )
                )
            }
            pool.append({"exhibit": exhibit})
    return displays, files, conditions, cards, by_proof, pools


DISPLAYS, FILES, CONDITIONS, CARDS, BY_PROOF, POOLS = _build()
ALL = tuple(case for pool in POOLS.values() for case in pool)


def _floor(exhibit):
    return DISPLAYS[exhibit]


def _provenance(exhibit):
    return FILES[exhibit]


def _condition(exhibit):
    return CONDITIONS[exhibit]


def _card(exhibit):
    return CARDS[exhibit]


def _mark_original(exhibit, record):
    placement, provenance = DISPLAYS[exhibit], BY_PROOF[record]
    if (
        placement["box"] is None
        or provenance["box"] != placement["box"]
        or provenance["toy"] != placement["toy"]
        or provenance["status"] != "verified"
        or provenance["relation"] != "original"
    ):
        return {"changed": False}
    return {"copy": "Original packaging"}


def _cases(rng, count, *, outcome=None):
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, calls, reply, outcome=None):
    return Task(
        key, ((request, *calls, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "display_ref"))
FLOOR = Call("floor", exhibit="{exhibit}", save_as="placement")
FILE = Call("provenance", exhibit="{exhibit}", save_as="provenance")
CONDITION = Call("condition", exhibit="{exhibit}")
CARD = Call("card", exhibit="{exhibit}")
MARK = Call("mark_original", exhibit="{exhibit}", record="{provenance.record}")
CHANGE = User(
    (
        'Mark the card at {exhibit} "Original packaging" only if the nearby box and displayed toy are the exact pair verified as original.',
        'At {exhibit}, label the displayed box "Original packaging" only with verified proof it originally belonged to the toy shown beside it.',
        'Change {exhibit} to "Original packaging" only if a box is present and a verified record calls that exact toy-box pair original.',
    )
)

SCHEMA = Schema(
    "toy_train_exhibit_packaging_display_association",
    (
        Tool(
            "floor",
            ("read_box_placement", "inspect_exhibit_neighbors"),
            (
                "Read the toy and box physically observed at the exhibit.",
                "Find what is beside the toy, without establishing provenance.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "provenance",
            ("read_pairing_file", "get_box_provenance"),
            (
                "Find the candidate pairing, its relation, and verification status.",
                "Read the archive record for the proposed toy and box link.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "condition",
            ("read_box_condition", "get_carton_wear_note"),
            (
                "Read the field note on condition of the box on display.",
                "Find the most recent visual condition note for the carton.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "card",
            ("read_packaging_card", "get_printed_box_copy"),
            (
                "Read the existing visitor label without changing it.",
                "Get the wording already printed on the packaging card.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "mark_original",
            ("mark_original_packaging", "publish_original_claim"),
            (
                "Set the card to Original packaging with a verified original-pair record.",
                "Publish Original packaging on the card when provenance supports the displayed pair.",
            ),
            (EXHIBIT, Parameter(("record", "pairing_ref"))),
        ),
    ),
    (
        _task(
            "nearby_box",
            User(
                (
                    "What box, if any, is actually sitting next to the toy at {exhibit}?",
                    "Read the floor placement at {exhibit}; I don't need a claim about that box.",
                    "At {exhibit}, which box did the floor observer see next to the toy?",
                )
            ),
            (FLOOR,),
            "Observed beside the toy: {placement.box}.",
        ),
        _task(
            "pairing_record",
            User(
                (
                    "Read the evidence on file for the candidate toy and box pairing at {exhibit}.",
                    "What relation does the archive file record at {exhibit}, and is it verified?",
                    "At {exhibit}, give the filed pairing and its status; don't relabel anything.",
                )
            ),
            (FILE,),
            "The file gives toy {provenance.toy} and box {provenance.box}: {provenance.relation}, {provenance.status}.",
        ),
        _task(
            "condition_note",
            User(
                (
                    "Tell me the visible wear noted for the box at {exhibit}.",
                    "What did the condition observer record at {exhibit}?",
                    "Get the visual condition note for the carton at {exhibit}, not its ownership history.",
                )
            ),
            (CONDITION,),
            "The condition note says: {result.note}.",
        ),
        _task(
            "printed_copy",
            User(
                (
                    "What words are already printed on the box card at {exhibit}?",
                    "Read the current visitor copy at {exhibit}; make no label changes.",
                    "I need the actual wording of the packaging sign at {exhibit}.",
                )
            ),
            (CARD,),
            'The card reads "{result.copy}".',
        ),
        _task(
            "publish",
            CHANGE,
            (FLOOR, FILE, MARK),
            'I updated the card to "{result.copy}".',
            "ready",
        ),
        _task(
            "hold_no_box",
            CHANGE,
            (FLOOR,),
            "No change: the floor record shows no box beside the toy.",
            "empty",
        ),
        _task(
            "hold_unverified",
            CHANGE,
            (FLOOR, FILE),
            "No change: the pairing record has not been verified.",
            "unverified",
        ),
        _task(
            "hold_other_toy",
            CHANGE,
            (FLOOR, FILE),
            "No change: the file names a different toy from the one on display.",
            "other_toy",
        ),
        _task(
            "hold_other_box",
            CHANGE,
            (FLOOR, FILE),
            "No change: the file names a different box from the one on display.",
            "other_box",
        ),
        _task(
            "hold_replacement",
            CHANGE,
            (FLOOR, FILE),
            "No change: the verified file identifies the box as a replacement.",
            "replacement",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("floor", _floor),
        ("provenance", _provenance),
        ("condition", _condition),
        ("card", _card),
        ("mark_original", _mark_original),
    )
}
