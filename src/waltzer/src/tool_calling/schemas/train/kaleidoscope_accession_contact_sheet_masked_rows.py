"""Resolve contact-sheet markers without disclosing or inferring masked content."""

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
    rng = Random(19315)
    sheets = {}
    for n in rng.sample(range(1000, 9900), 180):
        cell, adjacent = (f"C{k}" for k in rng.sample(range(10, 99), 2))
        panel, other_panel = rng.sample(("north", "south", "east", "west"), 2)
        roster, other_roster = (f"V{k}" for k in rng.sample(range(100, 999), 2))
        marks = rng.sample(("dash", "dot", "hatch", "ring"), 2)
        legends = {
            panel: (roster, *marks),
            other_panel: (other_roster, *reversed(marks)),
        }
        cells = {
            cell: (panel, rng.choice(marks)),
            adjacent: (other_panel, rng.choice(marks)),
        }
        # The source roster export is independent of contact-sheet layout and marks.
        returned_cell = rng.choices((cell, adjacent), weights=(5, 1))[0]
        status = rng.choice(("withheld", "verified empty", "no record"))
        receipts = {
            (roster, cell): (returned_cell, status),
            (other_roster, adjacent): (
                adjacent,
                rng.choice(("withheld", "verified empty")),
            ),
        }
        sheets[f"CS{n}"] = (cells, legends, receipts, cell)
    return sheets


SHEETS = _records()


def _cell(sheet, cell):
    panel, mark = SHEETS[sheet][0][cell]
    return {"panel": panel, "mark": mark}


def _legend(sheet, panel):
    roster, mask, blank = SHEETS[sheet][1][panel]
    return {"roster": roster, "masked_mark": mask, "blank_mark": blank}


def _roster(sheet, roster, cell):
    receipt = SHEETS[sheet][2].get((roster, cell))
    if receipt is None or receipt[1] == "no record":
        return {"cell": "none", "status": "no record"}
    return {"cell": receipt[0], "status": receipt[1]}


def _panels(sheet):
    return {"panels": ", ".join(sorted(SHEETS[sheet][1]))}


def _classification(sheet, cell):
    entry = _cell(sheet, cell)
    key = _legend(sheet, entry["panel"])
    receipt = _roster(sheet, key["roster"], cell)
    status = receipt["status"]
    if (
        entry["mark"] == key["masked_mark"]
        and receipt.get("cell") == cell
        and status == "withheld"
    ):
        return "withheld"
    if entry["mark"] == key["blank_mark"]:
        if status == "no record":
            return "no record"
        if receipt.get("cell") == cell and status == "verified empty":
            return "verified empty"
    return "conflict"


def _annotate(sheet, cell):
    if _classification(sheet, cell) != "verified empty":
        return {"status": "refused"}
    return {"status": "verified-empty note added"}


def _cases(rng, count, *, outcome=None):
    pool = [
        sheet
        for sheet, (_, _, _, cell) in SHEETS.items()
        if outcome is None or _classification(sheet, cell) == outcome
    ]
    for sheet in rng.choices(pool, k=count):
        _, _, _, cell = SHEETS[sheet]
        panel = _cell(sheet, cell)["panel"]
        yield {
            "sheet": sheet,
            "cell": cell,
            "panel": panel,
            "roster_id": _legend(sheet, panel)["roster"],
        }


REVIEW = User(
    (
        "Classify {sheet} cell {cell} using its panel legend and the matching cell in the separate roster. Add a note only if verified empty.",
        "On {sheet}, is {cell} withheld, confirmed empty, or missing a record? Use the scoped legend and roster; annotate verified emptiness only.",
        "Check {cell} on {sheet} against its legend and roster. Note verified emptiness only if both sources support that exact cell.",
    )
)


def _review(name, outcome, answer):
    steps = (
        REVIEW,
        Call("cell", sheet="{sheet}", cell="{cell}", save_as="entry"),
        Call("legend", sheet="{sheet}", panel="{entry.panel}", save_as="key"),
        Call(
            "roster",
            sheet="{sheet}",
            roster="{key.roster}",
            cell="{cell}",
            save_as="receipt",
        ),
    )
    if outcome == "verified empty":
        steps += (Call("annotate", sheet="{sheet}", cell="{cell}"),)
    return Task(
        name, ((*steps, Assistant((answer,))),), partial(_cases, outcome=outcome)
    )


def _read(name, prompts, call, answer):
    return Task(name, ((User(prompts), call, Assistant((answer,))),), _cases)


SHEET = Parameter(("sheet", "sheet_id"))
CELL = Parameter(("cell", "position"))
PANEL = Parameter(("panel", "section"))

SCHEMA = Schema(
    id="kaleidoscope_accession_contact_sheet_masked_rows",
    tools=(
        Tool(
            "cell",
            ("read_cell_mark", "inspect_contact_cell"),
            (
                "Read a cell's panel and printed mark only.",
                "Find the panel and symbol at a sheet position.",
            ),
            (SHEET, CELL),
        ),
        Tool(
            "legend",
            ("panel_legend", "read_mark_key"),
            (
                "Show blank and mask marks and the roster for a panel.",
                "Read one panel's symbol key and roster reference.",
            ),
            (SHEET, PANEL),
        ),
        Tool(
            "roster",
            ("roster_receipt", "find_roster_entry"),
            (
                "Look up a cell in a separate roster; read the returned cell and status.",
                "Find the roster's independent cell receipt.",
            ),
            (SHEET, Parameter(("roster", "ledger")), CELL),
        ),
        Tool(
            "panels",
            ("list_contact_panels", "sheet_sections"),
            (
                "List panels on a contact sheet without interpreting cells.",
                "Show available panel names.",
            ),
            (SHEET,),
        ),
        Tool(
            "annotate",
            ("note_verified_empty", "annotate_empty_cell"),
            (
                "Record a verified-empty note for a checked cell.",
                "Annotate only an independently confirmed blank cell.",
            ),
            (SHEET, CELL),
        ),
    ),
    tasks=(
        _read(
            "cell_only",
            (
                "What mark is printed at {sheet} cell {cell}, and in which panel? No annotation.",
                "Read the mark and panel at {cell} on {sheet}; don't infer what it covers.",
                "Just show the visible symbol and its panel for {sheet} position {cell}.",
            ),
            Call("cell", sheet="{sheet}", cell="{cell}"),
            "{result.panel} panel, {result.mark} mark. No contents inferred.",
        ),
        _read(
            "legend_only",
            (
                "What does the {panel} panel legend on {sheet} say, including its roster?",
                "Give the printed mask and blank symbols and roster for {sheet}'s {panel} panel.",
                "Open only the symbol key for {panel} on {sheet} and tell me which roster it cites.",
            ),
            Call("legend", sheet="{sheet}", panel="{panel}"),
            "Mask: {result.masked_mark}; blank: {result.blank_mark}; roster: {result.roster}.",
        ),
        _read(
            "roster_only",
            (
                "For {sheet}, find the separate roster {roster_id} receipt for {cell}. Show exactly what comes back.",
                "Check {sheet} roster {roster_id} for {cell}. I only want the returned roster entry.",
                "Run a roster lookup for {cell} in {roster_id} on {sheet}, without annotating the sheet.",
            ),
            Call("roster", sheet="{sheet}", roster="{roster_id}", cell="{cell}"),
            "Roster cell: {result.cell}; status: {result.status}. No annotation.",
        ),
        _read(
            "panel_list",
            (
                "Which panels are on {sheet}? Don't classify any individual cell.",
                "List the named sections of contact sheet {sheet}.",
                "Give me the panel names, not the cells, on {sheet}.",
            ),
            Call("panels", sheet="{sheet}"),
            "Panels: {result.panels}.",
        ),
        _review(
            "empty",
            "verified empty",
            "Verified empty: the scoped blank mark and exact roster entry agree. Added the note.",
        ),
        _review(
            "withheld",
            "withheld",
            "Withheld: the panel mark and exact roster entry agree. Nothing inferred or annotated.",
        ),
        _review(
            "unrecorded",
            "no record",
            "Blank mark, but no matching roster record. That's not verified empty; no note added.",
        ),
        _review(
            "unresolved",
            "conflict",
            "The panel mark and roster do not corroborate a status for this cell. No note or content inference.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("cell", _cell),
        ("legend", _legend),
        ("roster", _roster),
        ("panels", _panels),
        ("annotate", _annotate),
    )
}
