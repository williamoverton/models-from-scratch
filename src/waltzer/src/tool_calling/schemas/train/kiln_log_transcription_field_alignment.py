"""Align anonymized paper marks to archive columns without adjudicating copies."""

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


_FIELDS = ("Shelf", "Index", "Box", "Class", "Page", "Series")
_MARKS = ("@4", "+7", "~K", "2*", "=B", "^8", "?M", "6#", "!V", "Z%")


def _assignment(labels, marks, indices):
    return ", ".join(
        f"{label}={mark}"
        for label, mark in sorted(
            (labels[index], mark) for mark, index in zip(marks, indices)
        )
    )


def _fixtures():
    rng = Random(283418)
    rows, headers, copies = {}, {}, {}
    seen_rows, seen_headers, seen_copies = set(), set(), set()
    ids = iter(rng.sample(range(1000, 9999), 600))
    while len(rows) < 200:
        labels = rng.sample(_FIELDS, 3)
        marks = rng.sample(_MARKS, 2)
        edges = [rng.randrange(8, 15)]
        for _ in range(3):
            edges.append(edges[-1] + rng.randrange(18, 26))
        columns = tuple(zip(edges, (edge - 1 for edge in edges[1:])))
        true_columns = rng.sample(range(3), 2)
        free = next(i for i in range(3) if i not in true_columns)
        ink = [
            rng.randint(lo + 3, hi - 3) for lo, hi in (columns[i] for i in true_columns)
        ]
        positions = [(x - 1, x + 1) for x in ink]
        shape = rng.randrange(4)
        if shape in (1, 2):
            # The scuffed ruler mark can place this glyph on either side of a divider.
            blurred = next(
                j for j, col in enumerate(true_columns) if abs(col - free) == 1
            )
            divider = edges[max(true_columns[blurred], free)]
            positions[blurred] = divider - 2, divider + rng.randrange(0, 3)
        elif shape == 3:
            positions[1] = edges[-1] + 2, edges[-1] + 5
        copy_columns = true_columns[::-1] if rng.randrange(3) == 0 else true_columns
        line = tuple(marks), tuple(positions)
        ruler = tuple(labels), columns
        transcript = _assignment(labels, marks, copy_columns)
        if line in seen_rows or ruler in seen_headers or transcript in seen_copies:
            continue
        seen_rows.add(line)
        seen_headers.add(ruler)
        seen_copies.add(transcript)
        row, header, copy = (f"{prefix}{next(ids)}" for prefix in ("T", "H", "C"))
        rows[row] = *line, header, copy
        headers[header], copies[copy] = ruler, transcript
    return rows, headers, copies


ROWS, HEADERS, COPIES = _fixtures()


def _cases(rng, count):
    for row in rng.sample(tuple(ROWS), count):
        _, _, header, copy = ROWS[row]
        yield {"row": row, "header": header, "copy": copy}


def _row(row):
    marks, positions, header, copy = ROWS[row]
    evidence = "; ".join(
        f"{mark} at x={lo}–{hi}" for mark, (lo, hi) in zip(marks, positions)
    )
    return {"marks": evidence, "header": header, "copy": copy}


def _header(header):
    labels, columns = HEADERS[header]
    return {
        "columns": "; ".join(
            f"{label} x={lo}–{hi}" for label, (lo, hi) in zip(labels, columns)
        )
    }


def _align(row, header):
    marks, positions, linked_header, _ = ROWS[row]
    if header != linked_header:
        return {"finding": "That header is not linked to this row."}
    labels, columns = HEADERS[header]
    candidates = [
        [
            i
            for i, (left, right) in enumerate(columns)
            if max(lo, left) <= min(hi, right)
        ]
        for lo, hi in positions
    ]
    options = [
        _assignment(labels, marks, (a, b)) for a, b in product(*candidates) if a != b
    ]
    choices = " | ".join(options) or "none"
    if not options:
        finding = "No assignment fits the positions and one-mark-per-column rule."
    elif len(options) == 1:
        finding = f"Only position-supported assignment: {choices}."
    else:
        finding = f"Keep both position-supported assignments: {choices}."
    return {"assignments": choices, "finding": finding}


def _copy(copy):
    return {"fields": COPIES[copy]}


def _compare(copy, assignments):
    independent = COPIES[copy]
    options = assignments.split(" | ")
    if independent not in options:
        finding = "The independent copy conflicts with the position evidence."
    elif len(options) > 1:
        finding = (
            "The copy agrees with one reading; the position evidence still allows both."
        )
    else:
        finding = "The copy agrees with the sole position-supported reading."
    return {"fields": independent, "finding": finding}


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    id="kiln_log_transcription_field_alignment",
    offer_all_tools=True,
    tools=(
        Tool(
            "row",
            ("read_literal_row", "inspect_glyph_positions"),
            (
                "Read literal marks, inclusive x-ranges, and evidence links.",
                "Retrieve the source glyphs and their horizontal position evidence.",
            ),
            (Parameter(("row", "row_ref")),),
        ),
        Tool(
            "header",
            ("read_header_ruler", "lookup_column_limits"),
            (
                "Read labeled inclusive column ranges on a separate header.",
                "Show field names and x-boundaries from an archived header ruler.",
            ),
            (Parameter(("header", "ruler_ref")),),
        ),
        Tool(
            "align",
            ("align_catalog_fields", "enumerate_mark_placements"),
            (
                "Use a row and header to list all position-supported assignments, at most one mark per column.",
                "Fit literal marks to header columns by x-range without deciding ambiguous readings.",
            ),
            (Parameter(("row", "row_ref")), Parameter(("header", "ruler_ref"))),
        ),
        Tool(
            "copy",
            ("read_column_copy", "open_duplicate_row"),
            (
                "Read field assignments from an independent transcription copy.",
                "Retrieve the duplicate field readings without comparing them.",
            ),
            (Parameter(("copy", "copy_ref")),),
        ),
        Tool(
            "compare",
            ("compare_copy_assignments", "check_transcription_copy"),
            (
                "Compare a copy with pipe-separated supported assignments (or 'none').",
                "Check whether the duplicate matches an allowed assignment without resolving ambiguity.",
            ),
            (
                Parameter(("copy", "copy_ref")),
                Parameter(("assignments", "allowed_fields")),
            ),
        ),
    ),
    tasks=(
        _task(
            "align_only",
            (
                "Place the marks on row {row} using header {header}. Keep any competing readings.",
                "Which fields on {header} could contain the literal marks from {row}? Use just the positions.",
                "Compare positions on {row} with the column boundaries of {header}; enumerate supported assignments.",
            ),
            Call("align", row="{row}", header="{header}"),
            reply="{result.finding}",
        ),
        _task(
            "audit_copy",
            (
                "Align row {row} with its linked header, then see whether the independent copy fits. Preserve all allowed readings.",
                "Check transcription {row}: work out the column placements, then compare them with the linked duplicate.",
                "For {row}, list all possible assignments and say whether the independent copy agrees with any of them.",
            ),
            Call("row", save_as="source", row="{row}"),
            Call("align", save_as="placement", row="{row}", header="{source.header}"),
            Call(
                "compare", copy="{source.copy}", assignments="{placement.assignments}"
            ),
            reply="{placement.finding} Copy {source.copy}: {result.fields}. {result.finding}",
        ),
        _task(
            "header_only",
            (
                "What are the field names and inclusive x-ranges on header {header}? Don't assign any marks.",
                "Give me the separate heading ruler for {header}; I only need the column limits.",
                "Read {header}'s column labels and positions, not the data rows.",
            ),
            Call("header", header="{header}"),
            reply="{result.columns}.",
        ),
        _task(
            "copy_only",
            (
                "What assignments did copy {copy} record? Don't judge them against the original.",
                "Show the literal field readings in duplicate {copy}, as written.",
                "Read the independent transcription {copy} without aligning the scan.",
            ),
            Call("copy", copy="{copy}"),
            reply="Copy {copy}: {result.fields}.",
        ),
        _task(
            "hold_field_change",
            (
                "I'm not approving changes to {row}. Show the original marks and their x-ranges before I decide.",
                "Read the positions and literal glyphs on {row} for review; leave the catalog fields alone.",
                "Before anyone files a transcription for {row}, give me the raw marks and positions only.",
            ),
            Call("row", row="{row}"),
            reply="{result.marks}. No fields changed.",
        ),
    ),
)

SIMULATIONS = {
    "row": (direct_case, _row),
    "header": (direct_case, _header),
    "align": (direct_case, _align),
    "copy": (direct_case, _copy),
    "compare": (direct_case, _compare),
}
