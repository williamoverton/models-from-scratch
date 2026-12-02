"""Keep reback lettering and surviving original spine fragments distinct."""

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


_OLD = (
    "RIVER AIRS",
    "SIX DANCES",
    "WALTZ BOOK",
    "EVENING SONGS",
    "SPRING TUNES",
    "PIANO PIECES",
)
_NEW = (
    "FOLIO MUSIC",
    "DANCE ALBUM",
    "BOUND SCORES",
    "RECITAL SET",
    "SALON SONGS",
    "PIANO ALBUM",
)


def _review(layers, witness):
    older = layers["older"].removesuffix(" [unread]")
    rubbed = witness["rubbing"].split(" | ")[0]
    modern = layers["modern"]
    treatment = witness["treatment"]
    return (
        "agrees on visible text"
        if rubbed == older
        else "no witness"
        if rubbed == "not recorded"
        else "disagrees",
        "agrees"
        if treatment == modern
        else "no witness"
        if treatment == "not recorded"
        else "disagrees",
    )


def _archive():
    rng = Random(67643)
    keys = iter(f"{n:05x}" for n in rng.sample(range(0x10000, 0x100000), 3600))
    surveys, witnesses, notes = {}, {}, {}
    for _ in range(1200):
        spine, source, note_id = (next(keys) for _ in range(3))
        older, modern = rng.choice(_OLD), rng.choice(_NEW)
        rubbing = rng.choice(
            (
                older,
                older,
                rng.choice(tuple(word for word in _OLD if word != older)),
                "not recorded",
            )
        )
        treatment = rng.choice(
            (
                modern,
                modern,
                rng.choice(tuple(word for word in _NEW if word != modern)),
                "not recorded",
            )
        )
        suffix = rng.choice(("VOL. II", "BOOK A", "NOS. 4–7", "OP. 12"))
        surveys[spine] = {
            "older": f"{older} [unread]",
            "modern": modern,
            "source": source,
        }
        witnesses[source] = {
            "rubbing": rubbing
            if rubbing == "not recorded"
            else f"{rubbing} | {suffix}",
            "treatment": treatment,
        }
        if _review(surveys[spine], witnesses[source]) == (
            "agrees on visible text",
            "agrees",
        ):
            notes[spine] = note_id
    return surveys, witnesses, notes


_SURVEYS, _WITNESSES, _NOTES = _archive()
_BY_NOTE = {note_id: spine for spine, note_id in _NOTES.items()}


def _layer(spine, layer):
    return {"reading": _SURVEYS[spine][layer]}


def _survey(spine):
    return _SURVEYS[spine]


def _source(source):
    return _WITNESSES[source]


def _compare(spine):
    layers = _SURVEYS[spine]
    witness = _WITNESSES[layers["source"]]
    older, modern = _review(layers, witness)
    result = {
        "older": layers["older"],
        "modern": layers["modern"],
        "rubbing": witness["rubbing"],
        "treatment": witness["treatment"],
        "older_check": older,
        "modern_check": modern,
    }
    if spine in _NOTES:
        result["note_id"] = _NOTES[spine]
    return result


def _file(note_id):
    spine = _BY_NOTE[note_id]
    layers = _SURVEYS[spine]
    return {"recorded": f"{spine}: older {layers['older']}; modern {layers['modern']}."}


def _cases(rng, count, *, eligible=None):
    pool = tuple(
        spine for spine in _SURVEYS if eligible is None or (spine in _NOTES) == eligible
    )
    for _ in range(count):
        spine = rng.choice(pool)
        yield {
            "spine": spine,
            "layer": rng.choice(("older", "modern")),
            "source": _SURVEYS[spine]["source"],
        }


def _confirmed(rng, count):
    return _cases(rng, count, eligible=True)


def _unconfirmed(rng, count):
    return _cases(rng, count, eligible=False)


_FILE = User(
    (
        "File separate readings for spine {spine} only if both visible layers agree with their witnesses. Leave gaps unread.",
        "On {spine}, update the layer notes only with independent agreement on both readings. Don't fill missing letters.",
        "If the rubbing and treatment record corroborate the two visible layers of {spine}, file them separately without supplying unread text.",
    )
)
SPINE = Parameter(("spine", "spine_ref"))
SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("layer", _layer),
        ("survey", _survey),
        ("source", _source),
        ("compare", _compare),
        ("file", _file),
    )
}

SCHEMA = Schema(
    id="sheet_cover_bindery_rebacked_spine_inscription_layers",
    offer_all_tools=True,
    tools=(
        Tool(
            "layer",
            ("read_spine_layer", "transcribe_spine_surface"),
            (
                "Read one specified inscription layer.",
                "Transcribe the older or modern layer only.",
            ),
            (SPINE, Parameter(("layer", "inscription_layer"))),
        ),
        Tool(
            "survey",
            ("survey_spine_layers", "map_reback_lettering"),
            (
                "Read both physical layers and find their source packet.",
                "Separate current spine readings and locate witness records.",
            ),
            (SPINE,),
        ),
        Tool(
            "source",
            ("read_spine_witnesses", "inspect_rubbing_and_treatment"),
            (
                "Read a rubbing and treatment transcription by packet.",
                "Look up independent inscription witnesses.",
            ),
            (Parameter(("source", "packet_ref")),),
        ),
        Tool(
            "compare",
            ("check_spine_agreement", "reconcile_spine_sources"),
            (
                "Compare both visible layers against separate witnesses.",
                "Check corroboration layer by layer without filling gaps.",
            ),
            (SPINE,),
        ),
        Tool(
            "file",
            ("file_spine_readings", "record_inscription_layers"),
            (
                "File separately corroborated visible transcriptions.",
                "Record the verified layer readings, including gaps.",
            ),
            (Parameter(("note_id", "reading_token")),),
        ),
    ),
    tasks=(
        Task(
            "one_layer",
            (
                (
                    User(
                        (
                            "Read just the {layer} inscription on spine {spine}, leaving gaps unread.",
                            "What is physically legible in the {layer} layer of {spine}?",
                            "Transcribe the {layer} spine lettering of {spine} only.",
                        )
                    ),
                    Call("layer", spine="{spine}", layer="{layer}"),
                    Assistant(("{layer}: {result.reading}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "witness_packet",
            (
                (
                    User(
                        (
                            "Read the rubbing and treatment transcriptions from packet {source}.",
                            "What do the two inscription witnesses in {source} record?",
                            "For packet {source}, list the rubbing separately from the repair log reading.",
                        )
                    ),
                    Call("source", source="{source}"),
                    Assistant(
                        ("Rubbing: {result.rubbing}. Treatment: {result.treatment}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_layers",
            (
                (
                    User(
                        (
                            "Separate the original and replacement spine lettering physically readable on {spine}.",
                            "Give me the two observed inscription layers of {spine}, not the witness transcriptions.",
                            "On spine {spine}, list older and modern lettering separately; keep unread text unknown.",
                        )
                    ),
                    Call("survey", spine="{spine}"),
                    Assistant(("Older: {result.older}. Modern: {result.modern}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_only",
            (
                (
                    User(
                        (
                            "Check the inscription sources for agreement, layer by layer, on {spine}. No edits.",
                            "Does the rubbing agree with the older reading on {spine}, and does the repair log agree with the modern one? Just report.",
                            "For {spine}, review independent support for both visible layers without adding to either reading.",
                        )
                    ),
                    Call("compare", spine="{spine}"),
                    Assistant(
                        (
                            "Older {result.older}: rubbing {result.older_check}. Modern {result.modern}: treatment log {result.modern_check}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_confirmed",
            (
                (
                    _FILE,
                    Call("compare", save_as="review", spine="{spine}"),
                    Call("file", note_id="{review.note_id}"),
                    Assistant(("Filed {result.recorded}",)),
                ),
            ),
            _confirmed,
        ),
        Task(
            "hold_unconfirmed",
            (
                (
                    _FILE,
                    Call("compare", spine="{spine}"),
                    Assistant(
                        (
                            "Nothing filed. The older reading {result.older}: rubbing {result.older_check}. Modern {result.modern}: treatment log {result.modern_check}.",
                        )
                    ),
                ),
            ),
            _unconfirmed,
        ),
    ),
)
