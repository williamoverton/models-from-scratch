"""Interpret printed glyphs only within the exact hobby display legend and field."""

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


MARKS = ("–", "•", "×", "+", "○")
GRID_MEANINGS = (
    "printed pass marker",
    "printed stop marker without a time",
    "entry deliberately omitted",
    "see note",
    "entry not supplied",
)
NOTE_MEANINGS = (
    "note applies to this column",
    "note applies above",
    "note text continued",
    "note withheld",
    "no annotation printed",
)
FIELDS = ("arrival", "departure", "footnote")


def _fixtures():
    rng = Random(41013)
    legends, sheets, cards = {}, {}, {}
    editions = tuple(
        f"{name}/{revision}"
        for name in ("Alder", "Lark", "Kite", "Yew", "Rowan", "Pipit")
        for revision in range(1, 13)
    )
    for edition in editions:
        for field in FIELDS:
            readings = NOTE_MEANINGS if field == "footnote" else GRID_MEANINGS
            legends[edition, field] = dict(
                zip(rng.sample(MARKS, 4), rng.sample(readings, 4))
            )
    for _ in range(800):
        sheet = f"s{rng.getrandbits(40):010x}"
        card = f"k{rng.getrandbits(40):010x}"
        slot = rng.choice("BCDGHJ") + str(rng.randrange(2, 10))
        edition, field = rng.choice(editions), rng.choice(FIELDS)
        mark = rng.choice((*MARKS, *MARKS, "blurred", "blank"))
        # This is a separately keyed catalog gloss, not a call back into the legend.
        options = NOTE_MEANINGS if field == "footnote" else GRID_MEANINGS
        cards[card] = rng.choice(
            (*options, "not cataloged", *legends[edition, field].values())
        )
        sheets[sheet] = (
            slot,
            edition,
            field,
            mark,
            card,
            rng.choice(
                (
                    "no correction approval",
                    "replacement glyph missing",
                    "cell scope not pinned",
                )
            ),
        )
    return legends, sheets, cards


LEGENDS, SHEETS, CARDS = _fixtures()


def _cell(sheet, slot):
    address, edition, field, mark, card, _ = SHEETS[sheet]
    if address != slot:
        return {"status": "cell not scanned"}
    return {"imprint": edition, "field": field, "glyph": mark, "card": card}


def _legend(edition, field):
    return {
        "entries": "; ".join(
            f"{mark}={meaning}" for mark, meaning in LEGENDS[edition, field].items()
        )
    }


def _gloss(card):
    return {"archived_gloss": CARDS[card]}


def _imprint(sheet):
    slot, edition, field, *_ = SHEETS[sheet]
    return {"edition": edition, "scanned_cell": slot, "field": field}


def _authority(sheet):
    return {"correction_status": SHEETS[sheet][-1]}


def _cases(rng, count):
    for sheet in rng.sample(tuple(SHEETS), count):
        slot, edition, field, mark, card, _ = SHEETS[sheet]
        meaning = LEGENDS[edition, field].get(mark)
        if meaning:
            finding = f"In {edition}'s {field} field, {mark} means {meaning}."
        elif mark in ("blank", "blurred"):
            finding = (
                f"The {field} cell is {mark}; there is no readable marker to classify."
            )
        else:
            finding = f"{mark} isn't listed for the {field} field in {edition}; its meaning here is unsupported."
        gloss = CARDS[card]
        if gloss == "not cataloged":
            check = "No glossary transcription is filed."
        elif not meaning:
            check = f"The archive says '{gloss}', but the cell and legend don't establish that reading."
        elif gloss == meaning:
            check = "The archive transcription agrees."
        else:
            check = f"The archived gloss '{gloss}' disagrees with the pinned legend reading."
        yield {
            "sheet": sheet,
            "slot": slot,
            "edition": edition,
            "field": field,
            "finding": finding,
            "check": check,
        }


def _legend_cases(rng, count):
    for edition, field in rng.sample(tuple(LEGENDS), count):
        yield {"edition": edition, "field": field}


def _task(name, prompts, steps, reply, *, cases=_cases):
    return Task(name, ((User(prompts), *steps, Assistant((reply,))),), cases)


SHEET = Parameter(("sheet", "display_copy"))
EDITION = Parameter(("edition", "imprint"))
FIELD = Parameter(("field", "column_role"))
READ_CELL = Call("cell", sheet="{sheet}", slot="{slot}", save_as="cell")
READ_LEGEND = Call("legend", edition="{cell.imprint}", field="{cell.field}")
SCHEMA = Schema(
    id="railway_timetable_display_pass_stop_marker_semantics",
    offer_all_tools=True,
    tools=(
        Tool(
            "cell",
            ("read_marker_cell", "scan_display_slot"),
            (
                "Read one printed glyph, field, edition, and archive gloss link.",
                "Inspect a display cell as printed, including its legend imprint.",
            ),
            (SHEET, Parameter(("slot", "cell_address"))),
        ),
        Tool(
            "legend",
            ("read_marker_legend", "edition_field_key"),
            (
                "Get the exact edition's printed glyph meanings for one field.",
                "Look up symbols by imprint and column role.",
            ),
            (EDITION, FIELD),
        ),
        Tool(
            "gloss",
            ("read_archive_gloss", "catalog_marker_reading"),
            (
                "Read a separate catalog transcription of the marker's meaning.",
                "Retrieve the archivist's keyed gloss from its card.",
            ),
            (Parameter(("card", "gloss_ref")),),
        ),
        Tool(
            "imprint",
            ("read_display_imprint", "sheet_edition_stamp"),
            (
                "Read the sheet edition and scanned field pin without interpreting marks.",
                "Read imprint and scanned column context only.",
            ),
            (SHEET,),
        ),
        Tool(
            "authority",
            ("read_correction_status", "marker_edit_scope"),
            (
                "Check whether a printed-marker correction has approval and scope.",
                "Read correction paperwork metadata without editing.",
            ),
            (SHEET,),
        ),
    ),
    tasks=(
        _task(
            "interpret",
            (
                "What's the printed meaning of {slot} on {sheet} under its own legend? No inference about service.",
                "Decode {sheet} cell {slot} for its exact field and edition, if possible.",
                "Find out what {slot} denotes on hobby display {sheet}; stick to the printed key.",
            ),
            (READ_CELL, READ_LEGEND),
            "{finding}",
        ),
        _task(
            "verify",
            (
                "Read {slot} on {sheet} against its pinned key, then check the archived gloss.",
                "Does the catalog transcription of {sheet}/{slot} match the exact legend reading?",
                "Compare the printed meaning of {slot} on {sheet} with the archive's independent interpretation.",
            ),
            (
                READ_CELL,
                READ_LEGEND,
                Call("gloss", card="{cell.card}", save_as="gloss"),
            ),
            "{finding} {check}",
        ),
        _task(
            "raw",
            (
                "Read the literal mark at {slot} on {sheet}; don't interpret it.",
                "Just transcribe what the scan shows at {sheet}/{slot}.",
                "Is there a readable glyph in {sheet} cell {slot}?",
            ),
            (READ_CELL,),
            "Scan at {slot}: {cell.glyph}.",
        ),
        _task(
            "legend",
            (
                "List the {field} symbols in exact edition {edition}.",
                "Show the {edition} legend for {field}, without looking up a cell.",
                "Copy out the printed key for {edition}'s {field} field.",
            ),
            (Call("legend", edition="{edition}", field="{field}"),),
            "{result.entries}.",
            cases=_legend_cases,
        ),
        _task(
            "imprint",
            (
                "What edition and field were captured on {sheet}? No decoding.",
                "Read the imprint stamp and captured cell context for {sheet}.",
                "Which exact edition is {sheet}, and what field did its scan cover?",
            ),
            (Call("imprint", sheet="{sheet}"),),
            "{result.edition}; {result.field} cell {result.scanned_cell}.",
        ),
        _task(
            "authority",
            (
                "They asked me to 'fix the marker' on {sheet}, with no cell or approval. Check the paperwork first.",
                "Before any glyph replacement on {sheet}, check if the correction is scoped and authorized.",
                "What's the recorded correction status on {sheet}? I don't have enough detail to change it.",
            ),
            (Call("authority", sheet="{sheet}"),),
            "{result.correction_status}. No marker changed.",
        ),
    ),
)
SIMULATIONS = {
    "cell": (direct_case, _cell),
    "legend": (direct_case, _legend),
    "gloss": (direct_case, _gloss),
    "imprint": (direct_case, _imprint),
    "authority": (direct_case, _authority),
}
