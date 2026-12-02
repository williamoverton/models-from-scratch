"""Distinguish incorporated edition panels from reference-only candidates."""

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


def _fixtures():
    rng = Random(48531)
    refs = iter(rng.sample(range(10000, 100000), 7200))
    series = ("Button Harbor", "Clover Parade", "Biscuit Day", "Trolley Tales")
    editions = ("Sunday Leaf", "River Extra", "Noon Weekly", "Garden Mail")
    for _ in range(2400):
        entry, proof, clipping = (str(next(refs)) for _ in range(3))
        panel = f"P{rng.randint(1, 9)}"
        edition, other_edition = rng.sample(editions, 2)
        origin = f"{edition} p{rng.randint(2, 23)}"
        other_origin = f"{other_edition} p{rng.randint(2, 23)}"
        strip = rng.choice(series)
        use = rng.choice(("inserted", "comparison only", "not marked"))
        imprint = (
            "Town Album"
            if use == "comparison only"
            else rng.choice((origin, origin, other_origin, "unreadable"))
        )
        production = dict(
            panel=panel, source=origin, use=use, proof=proof, clipping=clipping
        )
        plate = dict(panel=panel, visible_source=imprint)
        card = dict(
            strip=strip, main_source="Town Album", alternate_witness="none filed"
        )
        envelope = dict(
            source=origin, handling=rng.choice(("sleeved", "flat folder", "scan only"))
        )
        yield entry, production, plate, card, envelope


_PRODUCTION, _PLATES, _CARDS, _ENVELOPES = {}, {}, {}, {}
for _entry, _note, _plate, _card, _envelope in _fixtures():
    _PRODUCTION[_entry], _CARDS[_entry] = _note, _card
    _PLATES[_note["proof"]] = _plate
    _ENVELOPES[_note["clipping"]] = _envelope


def _production(entry):
    return _PRODUCTION[entry]


def _plate(proof):
    return _PLATES[proof]


def _envelope(clipping):
    return _ENVELOPES[clipping]


def _index(entry):
    return _CARDS[entry]


def _agrees(note, plate):
    return (note["panel"], note["source"]) == (plate["panel"], plate["visible_source"])


def _file(entry, proof, panel, source):
    note = _PRODUCTION[entry]
    if (proof, panel, source) != (note["proof"], note["panel"], note["source"]):
        return {"status": "not filed: wrong witness"}
    if note["use"] != "inserted" or not _agrees(note, _PLATES[proof]):
        return {"status": "not filed: insertion unproven"}
    return {"status": "filed distinct-panel witness"}


def _cases(rng, count, *, outcome=None):
    candidates = []
    for entry, note in _PRODUCTION.items():
        agrees = _agrees(note, _PLATES[note["proof"]])
        branch = (
            ("used" if agrees else "dispute")
            if note["use"] == "inserted"
            else note["use"]
        )
        if outcome is None or branch == outcome:
            candidates.append(
                dict(entry=entry, proof=note["proof"], clipping=note["clipping"])
            )
    return rng.sample(candidates, count)


ENTRY = Parameter(("entry", "index_ref"))
PROOF = Parameter(("proof", "plate_ref"))
CLIPPING = Parameter(("clipping", "envelope_ref"))
CHANGE = User(
    (
        "For public-domain index entry {entry}, file an alternate edition witness only if its panel was used and the plate confirms the source. Leave the main source alone.",
        "Check {entry} for a composite panel; add the other edition as a panel witness only on confirmed use. Don't replace the strip source.",
        "Update only the panel witness on {entry} if the job records and final plate support a distinct edition actually included in the reprint.",
    )
)
NOTE = Call("production", entry="{entry}", save_as="note")
PLATE = Call("plate", proof="{note.proof}", save_as="plate")
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("production", _production),
        ("plate", _plate),
        ("envelope", _envelope),
        ("index", _index),
        ("file", _file),
    )
}
SCHEMA = Schema(
    id="comic_reprint_editorial_composite_witness",
    tools=(
        Tool(
            "production",
            ("read_composite_slip", "get_pasteup_log"),
            (
                "Read how a candidate clipping was used in a reprint",
                "Get panel placement and proof reference from production",
            ),
            (ENTRY,),
        ),
        Tool(
            "plate",
            ("inspect_final_plate", "read_plate_imprint"),
            (
                "Read the edition imprint independently visible on a proof",
                "Inspect what the finished plate shows at a panel",
            ),
            (PROOF,),
        ),
        Tool(
            "envelope",
            ("read_clipping_envelope", "get_clipping_storage"),
            (
                "Read the source and housing of a clipping",
                "Check a reference envelope without inferring panel use",
            ),
            (CLIPPING,),
        ),
        Tool(
            "index",
            ("read_reprint_entry", "get_index_sources"),
            (
                "Read the sources currently credited in the index",
                "Show the stored main source and alternate witness",
            ),
            (ENTRY,),
        ),
        Tool(
            "file",
            ("file_panel_witness", "record_composite_source"),
            (
                "File a proven distinct edition for one panel only",
                "Add a confirmed panel-level witness without replacing strip credit",
            ),
            (
                ENTRY,
                PROOF,
                Parameter(("panel", "panel_slot")),
                Parameter(("source", "edition_imprint")),
            ),
        ),
    ),
    tasks=(
        Task(
            "file_used_panel",
            (
                (
                    CHANGE,
                    NOTE,
                    PLATE,
                    Call(
                        "file",
                        entry="{entry}",
                        proof="{note.proof}",
                        panel="{plate.panel}",
                        source="{plate.visible_source}",
                    ),
                    Assistant(
                        (
                            "{result.status}: {plate.panel} from {plate.visible_source}. Main source unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="used"),
        ),
        Task(
            "withhold_conflicting_witness",
            (
                (
                    CHANGE,
                    NOTE,
                    PLATE,
                    Assistant(
                        (
                            "The slip names {note.source}; plate reading for {plate.panel}: {plate.visible_source}. No witness filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="dispute"),
        ),
        Task(
            "leave_unused_comparison",
            (
                (
                    CHANGE,
                    NOTE,
                    Assistant(
                        (
                            "{note.source} was marked comparison only, not used in {note.panel}. No index change.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="comparison only"),
        ),
        Task(
            "withhold_unmarked_use",
            (
                (
                    CHANGE,
                    NOTE,
                    Assistant(
                        (
                            "The slip doesn't say whether the {note.source} panel was used. I left the entry unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="not marked"),
        ),
        Task(
            "read_plate_only",
            (
                (
                    User(
                        (
                            "What edition is visible on proof {proof}? Read the plate itself.",
                            "Inspect plate {proof} and report its panel and printed source without editing the index.",
                            "On proof {proof}, what does the actual panel imprint say?",
                        )
                    ),
                    Call("plate", proof="{proof}"),
                    Assistant(
                        ("Plate {proof}, {result.panel}: {result.visible_source}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "locate_reference_clipping",
            (
                (
                    User(
                        (
                            "Where is clipping {clipping} housed and what edition does the envelope name?",
                            "Read the storage label for clipping {clipping}, not whether it made the reprint.",
                            "Check the reference envelope {clipping} for filing location and source.",
                        )
                    ),
                    Call("envelope", clipping="{clipping}"),
                    Assistant(("{result.source}; housing: {result.handling}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "report_stored_credit",
            (
                (
                    User(
                        (
                            "Show the strip and the witness already on index entry {entry}, not the production proposal.",
                            "What sources does the public-domain index currently credit on {entry}?",
                            "Look up the existing source and alternate-witness fields for {entry}; don't add anything.",
                        )
                    ),
                    Call("index", entry="{entry}"),
                    Assistant(
                        (
                            "{result.strip}: main source {result.main_source}; alternate witness: {result.alternate_witness}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
