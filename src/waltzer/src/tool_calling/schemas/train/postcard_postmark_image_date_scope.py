"""Keep postmark dates and exposure dates in separate catalogue fields."""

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
    rng = Random(213649)
    ids = iter(rng.sample(range(1 << 20, 1 << 24), 4 * 4096))
    rows = {}
    for _ in range(4096):
        card, sleeve, ticket, receipt = (f"{next(ids):06X}" for _ in range(4))
        year = rng.randrange(1904, 1950)
        mail = rng.randrange(1904, 1950)
        day = rng.randrange(1, 29)
        month = rng.choice(("FEB", "APR", "JUN", "SEP", "NOV"))
        mark = rng.choice(
            (f"{day} {month} {mail}", f"{day} {month} {str(mail)[:3]}?", f"{month} …")
        )
        legible = mark.endswith(str(mail))
        view = rng.choice(
            ("Market steps", "Ferry ramp", "Winter pier", "Cedar lane", "Town square")
        )
        kind = rng.choice(("Photographed", "Photographed", "Printed", "Copyright"))
        caption = f"{view}. {kind} {year}."
        log_year = (
            str(year + rng.choice((-4, -2, 0, 0, 0, 3)))
            if rng.random() < 0.9
            else "not dated"
        )
        field = rng.choice(("blank", "blank", "blank", "locked blank", "already dated"))
        rows[card] = (
            sleeve,
            ticket,
            receipt,
            mark,
            legible,
            caption,
            kind,
            str(year),
            log_year,
            field,
        )
    return rows


_CARDS = _records()
_SLEEVES = {row[0]: row[8] for row in _CARDS.values()}
_TICKETS = {row[1]: row for row in _CARDS.values()}


def _mark(card):
    _, _, _, mark, legible, *_ = _CARDS[card]
    return {"reading": mark, "complete": legible}


def _front(card):
    sleeve, _, _, _, _, caption, *_ = _CARDS[card]
    return {"caption": caption, "negative_sleeve": sleeve}


def _log(sleeve):
    return {"exposure_year": _SLEEVES[sleeve]}


def _preview(card):
    row = _CARDS[card]
    field = row[9]
    return {
        "image_year_field": field,
        **({"ticket": row[1]} if field == "blank" else {}),
    }


def _save(ticket, year):
    _, _, receipt, _, _, _, kind, caption_year, log_year, field = _TICKETS[ticket]
    if (
        field != "blank"
        or kind != "Photographed"
        or year != caption_year
        or year != log_year
    ):
        return {"status": "refused"}
    return {"status": "recorded image year", "receipt": receipt}


def _cases(rng, count, *, eligible=None):
    pool = []
    for card, row in _CARDS.items():
        sleeve, _, _, _, legible, _, kind, year, log_year, field = row
        if field != "blank":
            reason = f"the image-year field is {field}"
        elif kind != "Photographed":
            event = "the printing" if kind == "Printed" else "copyright"
            reason = f"the caption dates {event}, not the exposure"
        elif log_year == "not dated":
            reason = "the sleeve log has no exposure year to confirm the caption"
        elif log_year != year:
            reason = f"the caption dates the exposure to {year}, but the sleeve log says {log_year}"
        else:
            reason = ""
        if eligible is not None and eligible != (not reason):
            continue
        scope = (
            "This is mailing evidence, not an exposure date."
            if legible
            else "The mark is incomplete; it does not establish a full mailing date or an exposure date."
        )
        exposure = (
            f"The caption explicitly dates the exposure to {year}."
            if kind == "Photographed"
            else "The caption does not give an exposure year."
        )
        pool.append(
            dict(
                card=card, sleeve=sleeve, reason=reason, scope=scope, exposure=exposure
            )
        )
    return rng.sample(pool, count)


UPDATE = User(
    (
        "Fill in the image year for postcard {card} only if the field is editable and blank and the caption's exposure year matches the negative log. Don't use a postmark.",
        "Check whether {card} qualifies for an image-year update: blank writable field, explicit photograph date in the caption and the same exposure year in the sleeve log. Update only if all three hold.",
        "For {card}, enter a photograph year only in a blank editable field and only when both the caption and negative log independently date the exposure to that year. Leave mailing dates alone.",
    )
)
FRONT = Call("front", card="{card}", save_as="front")
UPDATE_READS = (
    UPDATE,
    Call("preview", card="{card}", save_as="permit"),
    FRONT,
    Call("log", sleeve="{front.negative_sleeve}", save_as="ledger"),
)
CARD = Parameter(("card", "postcard"))
SLEEVE = Parameter(("sleeve", "negative_ref"))

SIMULATIONS = {
    "mark": (direct_case, _mark),
    "front": (direct_case, _front),
    "log": (direct_case, _log),
    "preview": (direct_case, _preview),
    "save": (direct_case, _save),
}

SCHEMA = Schema(
    id="postcard_postmark_image_date_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "mark",
            ("read_postmark", "transcribe_cancellation"),
            (
                "Read the cancellation and its legibility.",
                "Transcribe visible postal date marks, including gaps.",
            ),
            (CARD,),
        ),
        Tool(
            "front",
            ("read_picture_caption", "inspect_postcard_face"),
            (
                "Read the exact caption and linked negative sleeve.",
                "Return the text under the view and its negative reference.",
            ),
            (CARD,),
        ),
        Tool(
            "log",
            ("read_exposure_log", "read_negative_sleeve"),
            (
                "Read the exposure year from a negative sleeve log.",
                "Get the photographer's exposure-year entry by sleeve.",
            ),
            (SLEEVE,),
        ),
        Tool(
            "preview",
            ("preview_image_year_edit", "inspect_date_field"),
            (
                "Read image-year field state and ticket; do not edit.",
                "Check whether a picture-year entry can be filled.",
            ),
            (CARD,),
        ),
        Tool(
            "save",
            ("record_image_year", "write_exposure_year"),
            (
                "Fill the scoped image-year field with a preview ticket.",
                "Save a corroborated exposure year on the prepared record.",
            ),
            (Parameter(("ticket", "edit_ref")), Parameter(("year", "image_year"))),
        ),
    ),
    tasks=(
        Task(
            "corroborated_entry",
            (
                (
                    *UPDATE_READS,
                    Call(
                        "save", ticket="{permit.ticket}", year="{ledger.exposure_year}"
                    ),
                    Assistant(
                        (
                            "Recorded {ledger.exposure_year} as the image year. Receipt: {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "withheld_entry",
            ((*UPDATE_READS, Assistant(("No update: {reason}.",))),),
            partial(_cases, eligible=False),
        ),
        Task(
            "postal_reading",
            (
                (
                    User(
                        (
                            "Read the postmark on {card}; show any gaps without dating the photo.",
                            "What can be read on the cancellation for {card}? Keep uncertain characters visible.",
                            "Transcribe the mailing mark on {card} exactly as far as it is legible. Don't infer chronology.",
                        )
                    ),
                    Call("mark", card="{card}"),
                    Assistant(("Postmark: ‘{result.reading}’. {scope}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "caption_only",
            (
                (
                    User(
                        (
                            "Quote the caption on {card}, without using the postmark or changing a date field.",
                            "What does the picture face of {card} actually say? Give the exact wording.",
                            "Read the printed caption for {card}. No inferred exposure year, please.",
                        )
                    ),
                    FRONT,
                    Assistant(("The caption reads ‘{front.caption}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "negative_register",
            (
                (
                    User(
                        (
                            "What's the exposure year in the negative sleeve log for {sleeve}? Don't edit anything.",
                            "Read the exposure-year entry for sleeve {sleeve}, not a postal mark.",
                            "What did the photographer's register record for exposure year on negative sleeve {sleeve}?",
                        )
                    ),
                    Call("log", sleeve="{sleeve}"),
                    Assistant(
                        ("Exposure-year entry for {sleeve}: {result.exposure_year}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_marks_and_caption",
            (
                (
                    User(
                        (
                            "Read both sides of {card}: quote the postmark and caption, and say whether the caption dates the exposure. Don't infer chronology.",
                            "For {card}, separate what the cancellation shows from what the image caption actually dates. Preserve gaps and leave both fields alone.",
                            "Give me the visible postmark and the exact caption on {card}. Is there an explicit photograph year, as opposed to a postal or printing year?",
                        )
                    ),
                    Call("mark", card="{card}", save_as="postmark"),
                    FRONT,
                    Assistant(
                        (
                            "Postmark: ‘{postmark.reading}’. {scope} Caption: ‘{front.caption}’. {exposure}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
