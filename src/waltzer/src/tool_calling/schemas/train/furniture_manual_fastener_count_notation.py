"""Read documented fastener quantities without giving installation guidance."""

from functools import partial
from itertools import product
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


_KINDS = ("bolt", "dowel", "washer", "nut", "pin", "spacer", "cam", "clip")
_MEANINGS = ("per kit", "per subassembly", "pictorial group")
_SYMBOLS = (
    "circle",
    "diamond",
    "triangle",
    "square",
    "flag",
    "star",
    "crescent",
    "hexagon",
)


def _fixtures():
    """Create varied legend mappings, entries and separate inventory observations."""
    rng = Random(21487)
    design = list(product(_KINDS, range(2, 10), range(2, 6), _MEANINGS, (False, True)))
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(design) * 4))
    keys, entries, slips, notes, cases = {}, {}, {}, {}, []
    for kind, printed, repeats, meaning, conflict in design:
        manual, entry, slip, note = (f"{next(refs):06X}" for _ in range(4))
        symbols = dict(zip(rng.sample(_SYMBOLS, 3), rng.sample(_MEANINGS, 3)))
        glyph = next(
            symbol for symbol, description in symbols.items() if description == meaning
        )
        count = printed * repeats if meaning == "per subassembly" else printed
        observed = count + rng.choice((-1, 1, 2)) if conflict else count
        keys[manual] = symbols
        entries[entry] = manual, kind, glyph, printed, repeats, slip
        slips[slip] = kind, observed, note
        notes[note] = rng.choice(
            (
                "counted loose",
                "counted in a sealed pouch",
                "bag count includes spares",
                "bag count excludes the display sample",
                "count checked at packing",
            )
        )
        cases.append(
            ({"manual": manual, "entry": entry}, meaning == "pictorial group", conflict)
        )
    return keys, entries, slips, notes, cases


_KEYS, _ENTRIES, _SLIPS, _NOTES, _FIXTURES = _fixtures()


def _legend(manual):
    """Read the edition-specific notation key."""
    return {
        "key": "; ".join(
            f"{symbol}: {meaning}" for symbol, meaning in _KEYS[manual].items()
        )
    }


def _mark(entry):
    """Read the printed mark and documented repeat count without interpreting them."""
    _, kind, glyph, printed, repeats, _ = _ENTRIES[entry]
    return {"fastener": kind, "mark": f"{glyph} {printed}", "repeat": str(repeats)}


def _preview(manual, entry):
    """Apply the correct edition's notation and expose only numeric kit claims."""
    expected, _, glyph, printed, repeats, slip = _ENTRIES[entry]
    if expected != manual:
        return {"finding": "entry is not indexed in this manual"}
    meaning = _KEYS[manual][glyph]
    common = {**_mark(entry), "meaning": meaning}
    if meaning == "pictorial group":
        return {**common, "quantity": "not documented"}
    quantity = printed * repeats if meaning == "per subassembly" else printed
    return {**common, "quantity": str(quantity), "slip": slip}


def _inventory(slip):
    """Read the separate packing slip observation for the marked item."""
    kind, observed, note = _SLIPS[slip]
    return {"fastener": kind, "count": str(observed), "note": note}


def _note(note):
    """Read one inventory note by its opaque reference."""
    return {"text": _NOTES[note]}


def _cases(rng, count, *, pictorial=None, conflict=None):
    """Sample distinct printed entries with a matching evidence branch."""
    return rng.sample(
        [
            fields
            for fields, picture, versus in _FIXTURES
            if (pictorial is None or picture == pictorial)
            and (conflict is None or versus == conflict)
        ],
        count,
    )


def _task(task_id, request, reply, *calls, **criteria):
    """Bind a fixture subset to one trace for an intent."""
    return Task(
        task_id, ((request, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_MANUAL = Parameter(("manual", "edition_ref"))
_ENTRY = Parameter(("entry", "fastener_mark_ref"))
_PREVIEW = Call("preview", save_as="claim", manual="{manual}", entry="{entry}")
_INVENTORY = Call("inventory", save_as="packed", slip="{claim.slip}")
_QUANTITY = User(
    (
        "For mark {entry} in manual {manual}, what does that numeral mean? Give a kit total only if the notation supports one.",
        "Is {entry} in {manual} a kit count, a subassembly count or a drawing group? Preview any documented kit total.",
        "Using {manual}'s notation, interpret {entry}. Don't treat a drawing group as a kit quantity.",
    )
)
_NOTE = User(
    (
        "For {entry} in {manual}, open the packing note only if a documented kit total matches the packing slip.",
        "Check the kit claim for {manual} mark {entry} against its slip. Read the note only if both give the same total.",
        "If entry {entry} in {manual} supports a kit count and inventory confirms it, read the packing note; otherwise explain.",
    )
)

SCHEMA = Schema(
    "furniture_manual_fastener_count_notation",
    (
        Tool(
            "legend",
            ("read_quantity_legend", "lookup_notation_key"),
            (
                "Read how edition symbols encode quantity scope.",
                "List the mark meanings in one manual's count legend.",
            ),
            (_MANUAL,),
        ),
        Tool(
            "mark",
            ("read_fastener_mark", "inspect_printed_number"),
            (
                "Read one fastener's printed mark and repeat count, without interpreting them.",
                "Inspect the raw fastener callout and documented subassembly count.",
            ),
            (_ENTRY,),
        ),
        Tool(
            "preview",
            ("preview_kit_quantity", "interpret_fastener_notation"),
            (
                "Use the edition legend to interpret a mark; a numeric kit claim carries a slip reference.",
                "Distinguish per-kit, per-subassembly and drawing-group counts.",
            ),
            (_MANUAL, _ENTRY),
        ),
        Tool(
            "inventory",
            ("read_packing_slip_count", "lookup_observed_bag_count"),
            (
                "Read a separate packing count and note reference from the slip.",
                "Check observed inventory by reference from a documented kit claim.",
            ),
            (Parameter(("slip", "inventory_ref")),),
        ),
        Tool(
            "note",
            ("read_packing_note", "open_count_annotation"),
            (
                "Open the non-procedural packing note by reference.",
                "Read the count annotation linked by the slip.",
            ),
            (Parameter(("note", "annotation_ref")),),
        ),
    ),
    (
        _task(
            "legend",
            User(
                (
                    "Read the quantity symbol legend for {manual}, not a particular entry.",
                    "What quantity scopes are keyed in manual {manual}?",
                    "Show the count notation key in {manual}; no totals needed.",
                )
            ),
            "Legend: {result.key}.",
            Call("legend", manual="{manual}"),
        ),
        _task(
            "raw_mark",
            User(
                (
                    "Read the printing and repeat count on {entry}, without interpreting its symbol.",
                    "What does the raw fastener entry {entry} show? I don't have its legend.",
                    "Show the literal mark and documented subassembly count for {entry}.",
                )
            ),
            "{result.fastener}: {result.mark}; subassemblies listed: {result.repeat}.",
            Call("mark", entry="{entry}"),
        ),
        _task(
            "quantity_documented",
            _QUANTITY,
            "{claim.fastener}: {claim.mark} is {claim.meaning}; the documented kit total is {claim.quantity}.",
            _PREVIEW,
            pictorial=False,
        ),
        _task(
            "quantity_pictorial",
            _QUANTITY,
            "{claim.fastener}: {claim.mark} is a pictorial group, not a documented kit quantity.",
            _PREVIEW,
            pictorial=True,
        ),
        _task(
            "note_confirmed",
            _NOTE,
            "The manual and slip agree on {packed.count} for {packed.fastener}. Note: {result.text}.",
            _PREVIEW,
            _INVENTORY,
            Call("note", note="{packed.note}"),
            pictorial=False,
            conflict=False,
        ),
        _task(
            "note_conflict",
            _NOTE,
            "The manual implies {claim.quantity} for {claim.fastener}, but the slip lists {packed.count}. No note opened.",
            _PREVIEW,
            _INVENTORY,
            pictorial=False,
            conflict=True,
        ),
        _task(
            "note_pictorial",
            _NOTE,
            "{claim.mark} is a pictorial group, so there is no documented kit total to verify. No note opened.",
            _PREVIEW,
            pictorial=True,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("legend", _legend),
        ("mark", _mark),
        ("preview", _preview),
        ("inventory", _inventory),
        ("note", _note),
    )
}
