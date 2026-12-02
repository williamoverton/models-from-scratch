"""Read archived scorecard marks under their own edition's legend."""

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


MARKS = ("dash", "ring", "dot", "slash")
VALUES = {"zero": "0", "unrecorded": "blank", "void": "void"}


def _archive():
    rng = Random(47021)
    editions = rng.sample(range(100, 1000), 5)
    meanings = list(VALUES)
    rng.shuffle(meanings)
    legends = {
        f"E{edition}": dict(zip(MARKS, meanings[offset:] + meanings[:offset]))
        for offset, edition in enumerate(editions[:3])
    }
    legends[f"E{editions[3]}"] = dict(zip(MARKS[1:], meanings))
    cards, scans, exports = {}, {}, {}
    refs = iter(rng.sample(range(1000, 9999), 3 * 420))
    for _ in range(420):
        card, scan, export = (f"{prefix}{next(refs)}" for prefix in "CSX")
        edition = f"E{rng.choice(editions)}"
        glyph = rng.choice(MARKS)
        indexed = rng.choice((glyph, glyph, glyph, glyph, *MARKS))
        cards[card] = {
            "edition": edition,
            "mark": indexed,
            "scan": scan,
            "export": export,
        }
        scans[scan] = {"mark": rng.choice((glyph, glyph, glyph, "illegible", *MARKS))}
        intended = VALUES.get(legends.get(edition, {}).get(glyph))
        exports[export] = {
            "value": rng.choice((*VALUES.values(), "6", intended or "blank"))
        }
    return legends, cards, scans, exports


LEGENDS, CARDS, SCANS, EXPORTS = _archive()


def _cell(card):
    return CARDS[card]


def _legend(edition, mark):
    if edition not in LEGENDS:
        return {"meaning": "no exact-edition legend"}
    return {"meaning": LEGENDS[edition].get(mark, "mark not defined")}


def _scan(scan):
    return SCANS[scan]


def _export(export):
    return EXPORTS[export]


def _edition(edition):
    return {"legend": "filed" if edition in LEGENDS else "not filed"}


def _verify(cell, meaning):
    mark = SCANS[cell["scan"]]["mark"]
    stored = EXPORTS[cell["export"]]["value"]
    if mark != cell["mark"]:
        return f"Unresolved: the scan reread says {mark}, not the indexed {cell['mark']}. The export shows {stored}; leave it unchanged."
    if meaning not in VALUES:
        return f"The mark agrees across reads, but its meaning is unresolved ({meaning}). The export shows {stored}; leave it unchanged."
    expected = VALUES[meaning]
    if stored != expected:
        return f"The legend implies {expected}, but the export shows {stored}. They disagree; no edit made."
    return f"The mark and legend support {expected}, and the export independently shows {stored}. They agree."


def _cases(rng, count):
    for card in rng.sample(tuple(CARDS), count):
        cell = CARDS[card]
        meaning = _legend(cell["edition"], cell["mark"])["meaning"]
        yield {
            "card": card,
            **cell,
            "reading": {
                "zero": "A recorded zero, not a blank.",
                "unrecorded": "Unrecorded, not a scored zero.",
                "void": "Voided; do not transcribe this as either zero or a missing entry.",
            }.get(meaning, f"Unresolved: {meaning}. Don't substitute zero or blank."),
            "audit": _verify(cell, meaning),
        }


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


CARD = Call("cell", card="{card}", save_as="cell")
LEGEND = Call("legend", edition="{cell.edition}", mark="{cell.mark}", save_as="key")
SCHEMA = Schema(
    id="jump_rope_scorecard_mark_meaning_by_legend",
    offer_all_tools=True,
    tools=(
        Tool(
            "cell",
            ("read_card_index", "indexed_cell"),
            (
                "Read indexed mark and edition for a scorecard cell.",
                "Get the cell's catalog entry and evidence links.",
            ),
            (Parameter(("card", "card_ref")),),
        ),
        Tool(
            "legend",
            ("decode_card_mark", "legend_entry"),
            (
                "Read one mark's meaning in the exact edition.",
                "Look up a glyph in its edition key.",
            ),
            (Parameter(("edition", "print_key")), Parameter(("mark", "glyph"))),
        ),
        Tool(
            "scan",
            ("reread_cell_scan", "scan_glyph"),
            (
                "Read a glyph independently from its scan.",
                "Return the scan reader's literal mark.",
            ),
            (Parameter(("scan", "image_ref")),),
        ),
        Tool(
            "export",
            ("read_export_value", "transcribed_cell"),
            (
                "Read the stored export cell, not the paper.",
                "Get the digitized scorecard value.",
            ),
            (Parameter(("export", "extract_ref")),),
        ),
        Tool(
            "edition",
            ("check_legend_filing", "edition_register"),
            (
                "Check whether an edition legend is on file.",
                "Read filing status for an exact print key.",
            ),
            (Parameter(("edition", "print_key")),),
        ),
    ),
    tasks=(
        _task(
            "interpret_cell",
            (
                "What does the archived mark on card {card} mean?",
                "Interpret the symbol on {card} using its own print edition.",
                "For {card}, tell me what the marked cell represents without changing anything.",
            ),
            CARD,
            LEGEND,
            Assistant(("{reading}",)),
        ),
        _task(
            "audit_export",
            (
                "Audit {card}: compare its index with the scan reread, then its legend meaning with the export. Don't edit.",
                "For {card}, reconcile the two mark readings and check the resulting value against the digitized cell.",
                "Does {card}'s export agree with the edition key? Cross-check the raw mark from the scan first.",
            ),
            CARD,
            Call("scan", scan="{cell.scan}", save_as="scan_read"),
            LEGEND,
            Call("export", export="{cell.export}", save_as="export_read"),
            Assistant(("{audit}",)),
        ),
        _task(
            "literal_index",
            (
                "Copy the glyph and print edition from the index for {card}; no interpretation.",
                "What mark and edition are indexed on card {card}?",
                "I'm cataloging {card}. Give me the raw indexed mark plus its edition.",
            ),
            CARD,
            Assistant(("The index lists {cell.mark} on edition {cell.edition}.",)),
        ),
        _task(
            "lookup_legend",
            (
                "In edition {edition}, what does a {mark} mean according to the key?",
                "Look up {mark} in the exact {edition} legend, not a neighboring printing.",
                "I have {edition} and the glyph {mark}. Read its legend entry.",
            ),
            Call("legend", edition="{edition}", mark="{mark}", save_as="key"),
            Assistant(("{reading}",)),
        ),
        _task(
            "read_scan",
            (
                "Just reread scan {scan}. What's the actual glyph?",
                "Give me the literal shape the second reader saw at {scan}.",
                "From image {scan}, transcribe the mark without interpreting it.",
            ),
            Call("scan", scan="{scan}", save_as="scan_read"),
            Assistant(("The scan reread reports {scan_read.mark}.",)),
        ),
        _task(
            "read_export",
            (
                "Which value is already stored at {export} in the export?",
                "Read the digitized cell {export}; I don't need the paper version.",
                "Report the current export value from {export}, as stored.",
            ),
            Call("export", export="{export}", save_as="export_read"),
            Assistant(("Stored export value: {export_read.value}.",)),
        ),
        _task(
            "check_filing",
            (
                "Do we have an exact legend filed for {edition}?",
                "Check the legend register for edition {edition}; no glyph lookup needed.",
                "Is the key for printing {edition} on file?",
            ),
            Call("edition", edition="{edition}", save_as="filing"),
            Assistant(("The exact legend for {edition} is {filing.legend}.",)),
        ),
    ),
)
SIMULATIONS = {
    "cell": (direct_case, _cell),
    "legend": (direct_case, _legend),
    "scan": (direct_case, _scan),
    "export": (direct_case, _export),
    "edition": (direct_case, _edition),
}
