"""Keep supplied index titles separate from legible source wording and fragments."""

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


_TITLES = (
    "Lemon Cakes",
    "Pear Tarts",
    "Rice Pudding",
    "Almond Wafers",
    "Plum Cakes",
    "Apple Pasties",
    "Orange Custard",
    "Oat Biscuits",
    "Quince Jelly",
    "Sponge Cakes",
)


def _fixtures():
    rng = Random(84023)
    sources, indexes, notes, catalog = {}, {}, {}, {}
    for keys in zip(*(rng.sample(range(0x100000), 4800) for _ in range(4))):
        item, entry, note, receipt = (f"{key:05x}" for key in keys)
        source_title, later_title = rng.sample(_TITLES, 2)
        survival = rng.choice(("complete", "fragment", "none", "uncertain"))
        literal = {
            "complete": source_title,
            "fragment": f"{source_title.split()[0]} […]",
            "none": "(no heading)",
            "uncertain": "(heading area lost)",
        }[survival]
        qualification = rng.choices(
            ("signed for this item", "unsigned", "signed for another item"), (3, 1, 1)
        )[0]
        sources[item] = {"source": literal, "survival": survival, "entry": entry}
        indexes[entry] = {"title": later_title, "note": note}
        note_title = (
            later_title
            if rng.random() < 0.83
            else rng.choice([title for title in _TITLES if title != later_title])
        )
        notes[note] = {"credit": qualification, "title": note_title}
        if (
            survival in ("fragment", "none")
            and qualification == "signed for this item"
            and note_title == later_title
        ):
            label = f"[{later_title}]"
            observed = rng.choices(
                ((literal, label), (later_title, label), (literal, later_title)),
                (6, 2, 2),
            )[0]
            catalog[receipt] = {"source": observed[0], "supplied": observed[1]}
        sources[item]["receipt"] = receipt
    return sources, indexes, notes, catalog


_SOURCES, _INDEX, _NOTES, _CATALOG = _fixtures()


def _read_source(item):
    row = _SOURCES[item]
    return {name: row[name] for name in ("source", "survival", "entry")}


def _read_index(entry):
    return _INDEX[entry]


def _read_note(note):
    return _NOTES[note]


def _file_supplied(item, title):
    row = _SOURCES[item]
    entry = _INDEX[row["entry"]]
    note = _NOTES[entry["note"]]
    if (
        row["survival"] not in ("none", "fragment")
        or title != entry["title"]
        or note != {"credit": "signed for this item", "title": title}
    ):
        raise ValueError("No qualified supplied title for this source")
    return {"receipt": row["receipt"]}


def _read_catalog(receipt):
    return _CATALOG[receipt]


def _cases(rng, count, intent):
    candidates = []
    for item, row in _SOURCES.items():
        entry, receipt = row["entry"], row["receipt"]
        index = _INDEX[entry]
        observed = _CATALOG.get(receipt)
        if intent in ("source", "index", "note") or intent == "catalog" and observed:
            candidates.append(
                {
                    "item": item,
                    "entry": entry,
                    "note": index["note"],
                    "receipt": receipt,
                }
            )
            continue
        if observed is None:
            outcome = "hold"
        elif observed["source"] != row["source"]:
            outcome = "source-drift"
        elif observed["supplied"] != f"[{index['title']}]":
            outcome = "credit-drift"
        else:
            outcome = "confirmed"
        if intent == outcome:
            candidates.append({"item": item})
    yield from rng.sample(candidates, count)


_REQUEST = User(
    (
        "For {item}, compare source and later index. Supply its title in brackets only for a blank or fragment, with a matching signed note for this item. Verify both fields.",
        "Keep the source wording at {item}. If blank or fragmentary and a signed item-specific note confirms the index wording, file that title in brackets. Read both fields back.",
        "Check {item} against the later index. For a blank or fragment, file the indexed title in brackets only if a signed note for this item has the same wording. Verify both fields.",
    )
)
_SOURCE = Call("source", item="{item}", save_as="literal")
_LATER = Call("index", entry="{literal.entry}", save_as="later")
_NOTE = Call("note", note="{later.note}", save_as="credit")
_FILE = Call("file", item="{item}", title="{later.title}", save_as="filing")
_VERIFY = Call("catalog", receipt="{filing.receipt}", save_as="stored")
_ITEM = Parameter(("item", "source_item"))
_ENTRY = Parameter(("entry", "later_index_line"))
_NOTE_KEY = Parameter(("note", "credit_slip"))
_RECEIPT = Parameter(("receipt", "catalog_ticket"))

SCHEMA = Schema(
    "recipe_title_index_anonymous_heading_source_priority",
    (
        Tool(
            "source",
            ("read_source_heading", "inspect_original_title"),
            (
                "Read surviving heading text and its state.",
                "Transcribe the source title area and return the index key.",
            ),
            (_ITEM,),
        ),
        Tool(
            "index",
            ("read_later_title", "get_index_title_candidate"),
            (
                "Return a later index title and its credit-note key.",
                "Read the title as listed in the subsequent index.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "note",
            ("read_title_credit", "inspect_editorial_note"),
            (
                "Check whether a title note is signed for this item.",
                "Read the scope and signature of a title-supply note.",
            ),
            (_NOTE_KEY,),
        ),
        Tool(
            "file",
            ("file_supplied_title", "save_bracketed_label"),
            (
                "File a qualified title in brackets without altering source text.",
                "Store supplied wording separately and return a receipt.",
            ),
            (_ITEM, Parameter(("title", "index_wording"))),
        ),
        Tool(
            "catalog",
            ("read_catalog_fields", "inspect_title_filing"),
            (
                "Read the stored source and supplied fields by receipt.",
                "Check both actual title fields in the catalog.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "source-transcription",
            (
                (
                    User(
                        (
                            "Quote only what survives in the heading at {item}.",
                            "Read the original title area at {item}; don't fill gaps from the index.",
                            "What remains of the source heading for {item}? No later title.",
                        )
                    ),
                    _SOURCE,
                    Assistant(("{literal.source} — {literal.survival}.",)),
                ),
            ),
            partial(_cases, intent="source"),
        ),
        Task(
            "later-index-only",
            (
                (
                    User(
                        (
                            "How is the title worded on later index line {entry}? No attribution yet.",
                            "Quote the title on index line {entry}; don't call it original.",
                            "Read {entry} in the later index and give me its title wording only.",
                        )
                    ),
                    Call("index", entry="{entry}"),
                    Assistant(("The later index reads “{result.title}”.",)),
                ),
            ),
            partial(_cases, intent="index"),
        ),
        Task(
            "check-note",
            (
                (
                    User(
                        (
                            "Is credit note {note} signed for this source item? Just check the note.",
                            "Read signature and scope on note {note}; don't file a title.",
                            "What authority is recorded on editorial slip {note}?",
                        )
                    ),
                    Call("note", note="{note}"),
                    Assistant(
                        ("The note gives “{result.title}” and is {result.credit}.",)
                    ),
                ),
            ),
            partial(_cases, intent="note"),
        ),
        Task(
            "stored-fields",
            (
                (
                    User(
                        (
                            "On receipt {receipt}, read the source wording and supplied label separately.",
                            "What was actually stored in both title fields under {receipt}?",
                            "Check filing {receipt} for the literal heading field and editorial label; no changes.",
                        )
                    ),
                    Call("catalog", receipt="{receipt}"),
                    Assistant(
                        ("Source: {result.source}. Supplied: {result.supplied}.",)
                    ),
                ),
            ),
            partial(_cases, intent="catalog"),
        ),
        Task(
            "insufficient-to-supply",
            (
                (
                    _REQUEST,
                    _SOURCE,
                    _LATER,
                    _NOTE,
                    Assistant(
                        (
                            "Source: {literal.source} ({literal.survival}). Index: “{later.title}”. Note: “{credit.title}”, {credit.credit}. The filing conditions weren't met; nothing filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="hold"),
        ),
        Task(
            "supplied-fields-confirmed",
            (
                (
                    _REQUEST,
                    _SOURCE,
                    _LATER,
                    _NOTE,
                    _FILE,
                    _VERIFY,
                    Assistant(
                        (
                            "Verified {stored.supplied} as supplied and the source field unchanged: {stored.source}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="confirmed"),
        ),
        Task(
            "source-field-disagrees",
            (
                (
                    _REQUEST,
                    _SOURCE,
                    _LATER,
                    _NOTE,
                    _FILE,
                    _VERIFY,
                    Assistant(
                        (
                            "The source field should be {literal.source}; the catalog instead shows the later title “{stored.source}”. The filing failed verification.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="source-drift"),
        ),
        Task(
            "credit-field-disagrees",
            (
                (
                    _REQUEST,
                    _SOURCE,
                    _LATER,
                    _NOTE,
                    _FILE,
                    _VERIFY,
                    Assistant(
                        (
                            "The source matches, but the supplied field has “{stored.supplied}” instead of [{later.title}]. The filing failed verification.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="credit-drift"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "source": (direct_case, _read_source),
    "index": (direct_case, _read_index),
    "note": (direct_case, _read_note),
    "file": (direct_case, _file_supplied),
    "catalog": (direct_case, _read_catalog),
}
