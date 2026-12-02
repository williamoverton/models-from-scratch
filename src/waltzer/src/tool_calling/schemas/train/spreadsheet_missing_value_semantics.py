"""Preserve blank, numeric zero and not-measured values in detached sheet exports."""

from collections import Counter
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


MARKERS = ("NM", "—", "n/m")
COUNTS = ("blank", "zero", "unmeasured")


def _build_sheets():
    rng = Random(181964)
    sheets = {}
    for number in rng.sample(range(1000, 10000), 216):
        marker = rng.choice(MARKERS)
        cells = (
            [None] * rng.randint(1, 3)
            + [0] * rng.randint(1, 3)
            + [marker] * rng.randint(1, 3)
        )
        cells += rng.sample(range(1, 48), rng.randint(1, 3))
        rng.shuffle(cells)
        has_legend = rng.choice((True, True, False))
        # A previous export may have coerced blanks to zero or missing measurements to blanks.
        archived_cells = list(cells)
        conversion = rng.choice((None, None, (None, 0), (marker, None), (marker, 0)))
        if conversion:
            before, after = conversion
            archived_cells[archived_cells.index(before)] = after
        archived = dict(
            zip(COUNTS, (archived_cells.count(value) for value in (None, 0, marker)))
        )
        sheets[f"SP-{number}"] = (tuple(cells), marker, has_legend, archived)
    return sheets


SHEETS = _build_sheets()


def _legend(sheet):
    _, marker, documented, _ = SHEETS[sheet]
    if documented:
        return {
            "finding": f"blank = not entered; 0 = recorded zero; {marker} = not measured",
            "marker": marker,
        }
    return {"finding": f"0 is numeric; the meaning of {marker} is undocumented"}


def _profile(sheet):
    cells, marker, _, _ = SHEETS[sheet]
    counts = Counter(cells)
    return {
        "blank": counts[None],
        "zero": counts[0],
        "marker": marker,
        "marked": counts[marker],
    }


def _normalized(sheet, marker):
    cells, stored_marker, documented, _ = SHEETS[sheet]
    if not documented or marker != stored_marker:
        return None
    return tuple(
        "not entered" if cell is None else "not measured" if cell == marker else cell
        for cell in cells
    )


def _preview(sheet):
    legend = _legend(sheet)
    if "marker" not in legend:
        return {"sample": f"Unavailable: {legend['finding']}."}
    sample = _normalized(sheet, legend["marker"])[:4]
    return {"sample": ", ".join(map(str, sample))}


def _export(sheet, marker):
    cells = _normalized(sheet, marker)
    if cells is None:
        return {"status": "blocked by legend"}
    csv = "\n".join(("value", *map(str, cells)))
    return {"copy": f"{sheet}-typed.csv", "rows": len(cells), "csv": csv}


def _check_previous(sheet, blank, zero, marked):
    expected = dict(zip(COUNTS, map(int, (blank, zero, marked))))
    observed = SHEETS[sheet][-1]
    differences = [
        f"{kind} {expected[kind]}→{observed[kind]}"
        for kind in COUNTS
        if expected[kind] != observed[kind]
    ]
    return {
        "finding": ", ".join(differences) if differences else "all three counts match"
    }


def _cases(rng, count, documented=None):
    pool = tuple(
        sheet
        for sheet, row in SHEETS.items()
        if documented is None or row[2] == documented
    )
    for _ in range(count):
        sheet = rng.choice(pool)
        yield {"sheet": sheet, "raw_marker": SHEETS[sheet][1]}


SHEET = Parameter(("sheet", "tab_ref"))
LEGEND = Call("legend", sheet="{sheet}", save_as="legend")
PROFILE = Call("profile", sheet="{sheet}", save_as="raw")
EXPORT_REQUEST = User(
    (
        "Create a detached typed CSV for {sheet} only if its legend identifies the not-measured marker. Keep it distinct from blanks and zero.",
        "Export a typed copy of {sheet}, leaving the source alone. If the legend doesn't tell us which mark means not measured, stop and ask.",
        "I need a separate CSV from {sheet} that preserves blank, measured zero and not measured. Check the legend and don't export if it can't support that distinction.",
    )
)

SCHEMA = Schema(
    id="spreadsheet_missing_value_semantics",
    offer_all_tools=True,
    tools=(
        Tool(
            "legend",
            ("read_cell_legend", "lookup_missing_codes"),
            (
                "Read the tab's documented meanings for blanks, zeros and marks.",
                "Look up which literal the sheet defines as not measured.",
            ),
            (SHEET,),
        ),
        Tool(
            "profile",
            ("count_raw_cells", "profile_literal_values"),
            (
                "Count literal blanks, numeric zeros and the text marker separately.",
                "Inspect raw cell frequencies without assigning meanings.",
            ),
            (SHEET,),
        ),
        Tool(
            "preview",
            ("preview_typed_cells", "sample_preserved_values"),
            (
                "Show up to four typed output cells using the legend; no write.",
                "Preview typed export values only when the legend is sufficient.",
            ),
            (SHEET,),
        ),
        Tool(
            "export",
            ("export_typed_copy", "write_separate_value_csv"),
            (
                "Create a detached typed CSV using the documented not-measured marker.",
                "Write a new copy that preserves blanks, numeric zeros and the legend's missing class.",
            ),
            (SHEET, Parameter(("marker", "not_measured_code"))),
        ),
        Tool(
            "check_previous",
            ("audit_saved_cell_counts", "compare_prior_export"),
            (
                "Compare expected blank, zero and marked counts with the archived export.",
                "Check whether the saved output preserved the three supplied source counts.",
            ),
            (
                SHEET,
                Parameter(("blank", "expected_blank")),
                Parameter(("zero", "expected_zero")),
                Parameter(("marked", "expected_not_measured")),
            ),
        ),
    ),
    tasks=(
        Task(
            "typed_export",
            (
                (
                    EXPORT_REQUEST,
                    LEGEND,
                    Call("export", sheet="{sheet}", marker="{legend.marker}"),
                    Assistant(
                        (
                            "Created {result.copy} with {result.rows} rows. Blank entries, numeric zeros and not-measured entries stayed distinct; the source was unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, documented=True),
        ),
        Task(
            "export_blocked",
            (
                (
                    EXPORT_REQUEST,
                    LEGEND,
                    Assistant(
                        (
                            "No CSV created: {legend.finding}. What does that marker mean in this sheet?",
                        )
                    ),
                ),
            ),
            partial(_cases, documented=False),
        ),
        Task(
            "read_legend",
            (
                (
                    User(
                        (
                            "What does the legend in {sheet} say about blank cells, zero and the text mark? Don't infer meanings.",
                            "Read the missing-value key for {sheet}; I just need the documented definitions.",
                            "Before I decide how to treat missing values in {sheet}, tell me what its own legend says.",
                        )
                    ),
                    LEGEND,
                    Assistant(("Legend for {sheet}: {legend.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "count_literals",
            (
                (
                    User(
                        (
                            "Count blanks, numeric zeros and text marks in {sheet} separately. Don't recode anything.",
                            "I need raw frequencies for {sheet}: empty, zero and the literal marker, not interpreted categories.",
                            "How many cells in {sheet} are blank, how many are actually zero, and how many contain the marker?",
                        )
                    ),
                    PROFILE,
                    Assistant(
                        (
                            "Blank: {raw.blank}; numeric zero: {raw.zero}; {raw.marker}: {raw.marked}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_conversion",
            (
                (
                    User(
                        (
                            "Can you show a few typed cells for {sheet} using its legend? Just preview; don't save.",
                            "Preview the first four values a typed CSV of {sheet} would contain. No export.",
                            "Show a sample of the preserved value types in {sheet}, if the legend supports it. Leave files alone.",
                        )
                    ),
                    Call("preview", sheet="{sheet}"),
                    Assistant(("Preview: {result.sample} No file written.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_archived_counts",
            (
                (
                    User(
                        (
                            "In {sheet}, {raw_marker} means not measured. Compare source blank, numeric zero and marker counts against the prior export. Don't rewrite it.",
                            "Audit the saved export for {sheet}: check that blank, zero and {raw_marker} (not measured) counts stayed the same.",
                            "For {sheet}, use {raw_marker} as the not-measured category. Do the three source counts agree with the archived CSV? Read only.",
                        )
                    ),
                    PROFILE,
                    Call(
                        "check_previous",
                        sheet="{sheet}",
                        blank="{raw.blank}",
                        zero="{raw.zero}",
                        marked="{raw.marked}",
                    ),
                    Assistant(
                        (
                            "Count audit (source→export where different): {result.finding}. No file changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "legend": (direct_case, _legend),
    "profile": (direct_case, _profile),
    "preview": (direct_case, _preview),
    "export": (direct_case, _export),
    "check_previous": (direct_case, _check_previous),
}
