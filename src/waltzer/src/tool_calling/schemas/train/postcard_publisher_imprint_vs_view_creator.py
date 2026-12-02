"""Read printed credits without promoting a publisher or an unlabeled name to creator."""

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

_NAMES = (
    "A. Moss",
    "C. Field",
    "L. Gorse",
    "M. Finch",
    "R. March",
    "E. Dale",
    "J. Vale",
    "S. Penn",
)


def _records():
    rng = Random(45207)
    ids = iter(rng.sample(range(1 << 20, 1 << 24), 3 * 4608))
    for _ in range(4608):
        card, ticket, receipt = (f"{next(ids):06X}" for _ in range(3))
        back_name = rng.choice(_NAMES)
        front_name = rng.choice((back_name, back_name, back_name, rng.choice(_NAMES)))
        back_role = rng.choice(
            ("publisher", "photographer", "photographer", "unspecified")
        )
        front_role = rng.choice(
            ("publisher", "photographer", "photographer", "unspecified", "none")
        )
        subject = rng.choice(
            (
                "Bay steps",
                "Maple quay",
                "West market",
                "Old mill",
                "Station bridge",
                "Harbor road",
            )
        )
        imprint = {
            "publisher": f"Published by {back_name}",
            "photographer": f"Photograph by {back_name}",
            "unspecified": back_name,
        }[back_role]
        credit = {
            "publisher": f"Published by {front_name}",
            "photographer": f"Photograph by {front_name}",
            "unspecified": front_name,
            "none": "",
        }[front_role]
        caption = f"{subject} — {credit}" if credit else subject
        field = rng.choice(
            (
                "editable blank",
                "editable blank",
                "editable blank",
                "locked blank",
                "already set",
            )
        )
        edition = rng.choice(
            (
                "linen reissue",
                "collotype issue",
                "gelatin silver",
                "tinted offset",
                "not recorded",
            )
        )
        yield (
            card,
            (
                ticket,
                receipt,
                imprint,
                caption,
                back_name,
                front_name,
                back_role,
                front_role,
                field,
                edition,
            ),
        )


_CARDS = dict(_records())
_TICKETS = {row[0]: row for row in _CARDS.values()}


def _imprint(card):
    return {"imprint": _CARDS[card][2]}


def _caption(card):
    return {"caption": _CARDS[card][3]}


def _preview(card):
    ticket, *_, field, _ = _CARDS[card]
    return {
        "photographer_field": field,
        **({"ticket": ticket} if field == "editable blank" else {}),
    }


def _write(ticket, name):
    _, receipt, _, _, back, front, back_role, front_role, field, _ = _TICKETS[ticket]
    if (
        field != "editable blank"
        or back_role != "photographer"
        or front_role != "photographer"
        or back != front
        or name != front
    ):
        return {"status": "refused"}
    return {"status": "photographer entered", "receipt": receipt}


def _edition(card):
    return {"edition": _CARDS[card][-1]}


def _credit(name, role):
    if role == "none":
        return "no name credit"
    if role == "unspecified":
        return f"{name} (role unspecified)"
    return f"{name} ({role})"


def _cases(rng, count, *, eligible=None):
    pool = []
    for card, (
        _,
        _,
        _,
        _,
        back,
        front,
        back_role,
        front_role,
        field,
        _,
    ) in _CARDS.items():
        back_credit = _credit(back, back_role)
        front_credit = _credit(front, front_role)
        if field != "editable blank":
            reason = f"the photographer field is {field}"
        elif back_role != "photographer" or front_role != "photographer":
            reason = f"an explicit photo credit is missing (imprint: {back_credit}; caption: {front_credit})"
        elif back != front:
            reason = f"the imprint credits {back}, but the caption credits {front}"
        else:
            reason = ""
        if eligible is None or eligible == (not reason):
            pool.append(
                dict(
                    card=card,
                    name=front,
                    back_credit=back_credit,
                    front_credit=front_credit,
                    reason=reason,
                )
            )
    return rng.sample(pool, count)


UPDATE = User(
    (
        "Fill the blank photographer field for {card} only if it is writable and both the printed imprint and caption explicitly credit the same photographer. Leave publisher alone.",
        "Check {card} for a photographer entry. Save it only if the field is blank and writable and both imprint and caption name the same person as photographer.",
        "On {card}, enter a photographer only in a blank editable field after the back imprint and picture caption agree on an explicit photo credit. Don't convert a publisher credit.",
    )
)
IMPRINT = Call("imprint", card="{card}", save_as="back")
CAPTION = Call("caption", card="{card}", save_as="front")
PREVIEW = Call("preview", card="{card}", save_as="permit")
UPDATE_READS = (UPDATE, PREVIEW, IMPRINT, CAPTION)
CARD = Parameter(("card", "postcard_ref"))

SIMULATIONS = {
    "imprint": (direct_case, _imprint),
    "caption": (direct_case, _caption),
    "preview": (direct_case, _preview),
    "write": (direct_case, _write),
    "edition": (direct_case, _edition),
}

SCHEMA = Schema(
    id="postcard_publisher_imprint_vs_view_creator",
    offer_all_tools=True,
    tools=(
        Tool(
            "imprint",
            ("transcribe_reverse_imprint", "read_postcard_imprint"),
            (
                "Return the exact back imprint.",
                "Read the wording of the printed imprint on the reverse.",
            ),
            (CARD,),
        ),
        Tool(
            "caption",
            ("transcribe_view_caption", "read_face_credit"),
            (
                "Read the exact caption and any printed credit text.",
                "Return the wording printed below the postcard view.",
            ),
            (CARD,),
        ),
        Tool(
            "preview",
            ("preview_photographer_entry", "inspect_creator_field"),
            (
                "Read photographer field state and preview ticket, without editing.",
                "Check whether the photographer field can be filled.",
            ),
            (CARD,),
        ),
        Tool(
            "write",
            ("record_view_photographer", "set_postcard_photographer"),
            (
                "Enter a photographer on a prepared blank field.",
                "Save a corroborated photographer with an edit ticket.",
            ),
            (Parameter(("ticket", "edit_ref")), Parameter(("name", "photographer"))),
        ),
        Tool(
            "edition",
            ("read_print_edition", "lookup_postcard_issue"),
            (
                "Read the catalogued issue or printing series.",
                "Look up edition and print-series metadata.",
            ),
            (CARD,),
        ),
    ),
    tasks=(
        Task(
            "agreed_credit_entry",
            (
                (
                    *UPDATE_READS,
                    Call("write", ticket="{permit.ticket}", name="{name}"),
                    Assistant(
                        (
                            "Entered {name} as photographer. Publisher was not changed. Receipt: {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "withheld_credit_entry",
            ((*UPDATE_READS, Assistant(("No photographer entered: {reason}.",))),),
            partial(_cases, eligible=False),
        ),
        Task(
            "read_reverse",
            (
                (
                    User(
                        (
                            "What exactly is printed in the back imprint on {card}, and what role does it state?",
                            "Read the reverse imprint on {card}. Distinguish a publisher, a photographer and an unlabeled name.",
                            "Quote the imprint on {card}; don't assign a role unless that imprint names it.",
                        )
                    ),
                    IMPRINT,
                    Assistant(("Imprint: ‘{back.imprint}’. Credit: {back_credit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_front",
            (
                (
                    User(
                        (
                            "Quote the view caption on {card} and tell me how it credits any name it includes.",
                            "Read the face of {card}; what role, if any, does the caption actually give?",
                            "What is the exact caption for {card}? Treat an unlabeled name as unspecified.",
                        )
                    ),
                    CAPTION,
                    Assistant(("Caption: ‘{front.caption}’. Credit: {front_credit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "status_only",
            (
                (
                    User(
                        (
                            "Can the photographer field for {card} be filled? Just check its state; don't review credits or make any changes.",
                            "Is {card}'s photographer field writable and blank? No edit or evidence review yet.",
                            "Show the current entry state of {card}'s photographer field. Don't enter a credit.",
                        )
                    ),
                    PREVIEW,
                    Assistant(
                        (
                            "The photographer field is {permit.photographer_field}. Nothing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_credits_read_only",
            (
                (
                    User(
                        (
                            "Compare the back imprint and front caption on {card}. Report the credited roles separately and don't edit the record.",
                            "On {card}, compare how the imprint and caption credit names. No catalogue update.",
                            "Distinguish the credits on the two sides of {card}; leave unattributed roles unspecified and don't write anything.",
                        )
                    ),
                    IMPRINT,
                    CAPTION,
                    Assistant(("Imprint: {back_credit}. Caption: {front_credit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_edition_only",
            (
                (
                    User(
                        (
                            "What's the recorded print edition for {card}? Don't read a name credit into it.",
                            "Look up {card}'s issue or printing series; leave photographer and publisher alone.",
                            "Read the current printing-series entry for {card}, not the imprint credit.",
                        )
                    ),
                    Call("edition", card="{card}"),
                    Assistant(("Catalogued print edition: {result.edition}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
