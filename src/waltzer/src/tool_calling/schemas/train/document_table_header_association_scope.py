"""Compare scoped table links to the visual header coverage and reader output."""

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


def _fixtures():
    rng = Random(75421)
    positions = list(product(range(5, 20), repeat=2))
    states = ("ready", "current", "gap", "overlap")
    positions_by_world = [
        (row, col, state) for row, col in positions for state in states
    ]
    rng.shuffle(positions_by_world)
    captures = Random("table header captures").sample(
        range(1 << 24), len(positions_by_world)
    )
    for number, (row, col, state) in enumerate(positions_by_world):
        cell = f"K{number:03d}"
        at = f"R{row}C{col}"
        # Row headers occupy the left band; column headers occupy the top band.
        r_edge, c_edge = (rng.choice((-1, 1)) for _ in range(2))
        primary_row = sorted((row, row - r_edge * rng.randint(0, 2)))
        primary_col = sorted((col, col - c_edge * rng.randint(0, 2)))
        second_row = sorted((row + r_edge, row + r_edge * rng.randint(1, 3)))
        second_col = sorted((col + c_edge, col + c_edge * rng.randint(1, 3)))
        gap_axis = rng.choice(("row", "column"))
        if state == "gap":
            if gap_axis == "row":
                primary_row = sorted((row - r_edge, row - r_edge * rng.randint(1, 3)))
            else:
                primary_col = sorted((col - c_edge, col - c_edge * rng.randint(1, 3)))
        if state == "overlap":
            if gap_axis == "row":
                second_row = sorted((row + r_edge * rng.randint(1, 2), row))
            else:
                second_col = sorted((col + c_edge * rng.randint(1, 2), col))
        rb, sb = rng.sample((1, 2), 2)
        cb, db = rng.sample((1, 2), 2)
        r, r2 = f"R{primary_row[0]}C{rb}", f"R{second_row[0]}C{sb}"
        c, c2 = f"R{cb}C{primary_col[0]}", f"R{db}C{second_col[0]}"
        rows = [(r, *primary_row), (r2, *second_row)]
        cols = [(c, *primary_col), (c2, *second_col)]
        rng.shuffle(rows)
        rng.shuffle(cols)
        old = (r, c) if state == "current" else rng.choice(((r2, c), (r, c2), (r2, c2)))
        # Uniqueness of coverage and disagreement with stored tags are separate tests.
        if state in ("gap", "overlap"):
            old = rng.choice(((r, c), (r2, c), (r, c2), (r2, c2)))
        saved = rng.choice((old, old, (r2, c), (r, c2)))
        exported = rng.choice(((r, c), (r, c), (r2, c), (r, c2)))
        proof = (
            f"Reader export for {at} agrees: row {r}; column {c}."
            if exported == (r, c)
            else f"Reader export for {at} still disagrees: row {exported[0]}; column {exported[1]}. "
            f"The edit requested row {r}; column {c}."
        )
        issue = (
            f"{at} already links to row {r} and column {c}."
            if state == "current"
            else f"{at} has no covering {gap_axis} header."
            if state == "gap"
            else f"{at} has two covering {gap_axis} headers."
            if state == "overlap"
            else ""
        )
        yield (
            cell,
            {
                "at": at,
                "rows": rows,
                "cols": cols,
                "old": old,
                "saved": saved,
                "capture": f"{captures[number]:06x}" if state == "ready" else None,
                "exported": exported,
                "state": state,
                "issue": issue,
                "proof": proof,
            },
        )


CELLS = dict(_fixtures())


def _visual(cell):
    row = CELLS[cell]
    return {"at": row["at"], "row_bands": row["rows"], "column_bands": row["cols"]}


def _tags(cell):
    record = CELLS[cell]
    row, col = record["old"]
    return {"at": record["at"], "row": row, "column": col}


def _targets(record):
    row, col = map(int, record["at"][1:].split("C"))
    (r,) = (ref for ref, lo, hi in record["rows"] if lo <= row <= hi)
    (c,) = (ref for ref, lo, hi in record["cols"] if lo <= col <= hi)
    return r, c


def _preview(cell):
    record = CELLS[cell]
    row, col = _targets(record)
    if (row, col) == record["old"]:
        raise ValueError("Cell already has the covering headers")
    return {"at": record["at"], "row": row, "column": col, "written": False}


def _apply(cell, row, column):
    record = CELLS[cell]
    if (row, column) != _targets(record) or (row, column) == record["old"]:
        raise ValueError("Not a scoped header correction")
    return {"snapshot": record["capture"], "at": record["at"]}


def _export(cell, snapshot):
    record = CELLS[cell]
    if snapshot != "saved" and (
        record["capture"] is None or snapshot != record["capture"]
    ):
        raise ValueError("Snapshot belongs to another cell")
    row, col = record["saved" if snapshot == "saved" else "exported"]
    return {"at": record["at"], "row": row, "column": col}


def _cases(rng, count, *, states=None):
    pool = {}
    for cell, record in CELLS.items():
        if states is None or record["state"] in states:
            pool.setdefault(record["at"], []).append(cell)
    for pos in rng.sample(tuple(pool), count):
        cell = rng.choice(pool[pos])
        record = CELLS[cell]
        case = {"cell": cell, "issue": record["issue"], "proof": record["proof"]}
        if record["state"] == "ready":
            case["row"], case["column"] = _targets(record)
        yield case


CELL = Parameter(("cell", "cell_key"))
VISUAL = Call("visual", cell="{cell}", save_as="view")
TAGS = Call("tags", cell="{cell}", save_as="tags")
SAVED = Call("export", cell="{cell}", snapshot="saved", save_as="readback")
PREVIEW = User(
    (
        "For cell {cell}, preview a header-link correction if visual coverage uniquely identifies a row and column header and the saved links differ. Don't apply.",
        "Dry run for {cell} only: compare visual header spans and stored tags. Show a correction only if both headers are unambiguous and a change is needed.",
        "Show what link repair you'd make to {cell}, if needed and supported by one covering header per axis. No write.",
    )
)
APPLY = User(
    (
        "Correct only the header links on {cell} if the visual spans identify exactly one header per axis and the tags differ. Verify in the reader export.",
        "On {cell}, apply a needed row/column link repair only if both headers are unambiguous. Check the resulting reader export.",
        "If the visual header coverage uniquely supports a change, fix {cell} alone and check the exported references.",
    )
)


def _task(id, steps, *states):
    return Task(id, (steps,), partial(_cases, states=states or None))


SCHEMA = Schema(
    "document_table_header_association_scope",
    (
        Tool(
            "visual",
            ("read_header_bands", "inspect_visual_spans"),
            (
                "Read cell coordinate and visual headers with inclusive index spans.",
                "Get visual row and column header coverage for a cell.",
            ),
            (CELL,),
        ),
        Tool(
            "tags",
            ("read_cell_header_links", "inspect_cell_tags"),
            (
                "Read stored row and column references.",
                "Get the cell's semantic header links.",
            ),
            (CELL,),
        ),
        Tool(
            "preview",
            ("preview_cell_links", "dry_run_header_fix"),
            (
                "Preview a scoped correction without writing.",
                "Show the proposed links for one verified cell.",
            ),
            (CELL,),
        ),
        Tool(
            "apply",
            ("set_cell_header_links", "write_scoped_header_tags"),
            (
                "Write exact row and column links on one cell.",
                "Set two semantic refs on the selected cell.",
            ),
            (CELL, Parameter(("row", "row_ref")), Parameter(("column", "column_ref"))),
        ),
        Tool(
            "export",
            ("read_reader_snapshot", "inspect_exported_links"),
            (
                "Read exact header refs from a saved or edit-receipt snapshot.",
                "Inspect reader export by cell and snapshot key.",
            ),
            (CELL, Parameter(("snapshot", "capture"))),
        ),
    ),
    (
        _task(
            "visual-bands",
            (
                User(
                    (
                        "Show me the visual header spans around {cell}.",
                        "What row and column headers are printed near {cell}? Include coverage.",
                        "Read the visual coverage intervals at {cell}, not its tags.",
                    )
                ),
                VISUAL,
                Assistant(
                    (
                        "{view.at}: row spans {view.row_bands}; column spans {view.column_bands}.",
                    )
                ),
            ),
        ),
        _task(
            "stored-links",
            (
                User(
                    (
                        "Which header references are stored on {cell}?",
                        "Read the tags of {cell}; leave the document alone.",
                        "For {cell}, tell me its stored row and column links.",
                    )
                ),
                TAGS,
                Assistant(
                    (
                        "Stored row reference: {tags.row}; column reference: {tags.column}.",
                    )
                ),
            ),
        ),
        _task(
            "saved-export",
            (
                User(
                    (
                        "Read the saved reader export at {cell}; give both header refs.",
                        "What refs does the saved reader snapshot show for {cell}?",
                        "For {cell}, check exported header references in the saved snapshot.",
                    )
                ),
                SAVED,
                Assistant(
                    (
                        "At {readback.at}, the reader exports row {readback.row} and column {readback.column}.",
                    )
                ),
            ),
        ),
        _task(
            "preview-needed",
            (
                PREVIEW,
                VISUAL,
                TAGS,
                Call("preview", cell="{cell}", save_as="draft"),
                Assistant(
                    (
                        "Preview for {draft.at}: row {draft.row}, column {draft.column}. Nothing was written.",
                    )
                ),
            ),
            "ready",
        ),
        *(
            _task(
                f"preview-{state}",
                (PREVIEW, VISUAL, TAGS, Assistant(("{issue} Nothing was written.",))),
                state,
            )
            for state in ("current", "gap", "overlap")
        ),
        _task(
            "apply-needed",
            (
                APPLY,
                VISUAL,
                TAGS,
                Call(
                    "apply",
                    cell="{cell}",
                    row="{row}",
                    column="{column}",
                    save_as="edit",
                ),
                Call(
                    "export",
                    cell="{cell}",
                    snapshot="{edit.snapshot}",
                    save_as="readback",
                ),
                Assistant(("{proof}",)),
            ),
            "ready",
        ),
        _task(
            "apply-already-correct",
            (APPLY, VISUAL, TAGS, Assistant(("{issue} I left the links alone.",))),
            "current",
        ),
        _task(
            "apply-nonunique-coverage",
            (APPLY, VISUAL, TAGS, Assistant(("{issue} I left the links alone.",))),
            "gap",
            "overlap",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "visual": (direct_case, _visual),
    "tags": (direct_case, _tags),
    "preview": (direct_case, _preview),
    "apply": (direct_case, _apply),
    "export": (direct_case, _export),
}
