"""Preview serial assignments without reserving numbers or using sheet cells."""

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


_ROWS = "AB"
_COLUMNS = (1, 2, 3)
_CELLS = tuple(f"{row}{col}" for row in _ROWS for col in _COLUMNS)
_ORDERS = ("row-major", "column-major", "serpentine rows")


def _records():
    rng = Random(1674)
    jobs, runs, proofs = {}, {}, {}
    for job, run, proof in zip(*(rng.sample(range(1000, 9999), 240) for _ in range(3))):
        job, run, proof = f"J{job}", f"R{run}", f"P{proof}"
        order = rng.choice(_ORDERS)
        occupied = frozenset(rng.sample(_CELLS, rng.randrange(4)))
        start = rng.randrange(120, 980)
        void = frozenset(rng.sample(range(start, start + 8), rng.randrange(4)))
        runs[run] = order, occupied, start, void, proof
        jobs[job] = run
        # Separate staging export, which may have used a different traversal or start.
        staged_order = rng.choice(_ORDERS) if rng.random() < 0.35 else order
        staged_start = start + rng.choice((0, 0, 0, 0, 1))
        raster = {
            "row-major": ("A1", "A2", "A3", "B1", "B2", "B3"),
            "column-major": ("A1", "B1", "A2", "B2", "A3", "B3"),
            "serpentine rows": ("A1", "A2", "A3", "B3", "B2", "B1"),
        }[staged_order]
        available = (
            serial
            for serial in range(staged_start, staged_start + len(_CELLS) + len(void))
            if serial not in void
        )
        proofs[proof] = (
            run,
            dict(zip((cell for cell in raster if cell not in occupied), available)),
        )
    return jobs, runs, proofs


_JOBS, _RUNS, _PROOFS = _records()


def _list(items):
    return ", ".join(map(str, items)) or "none"


def _find(job):
    return {"run": _JOBS[job]}


def _cells(run):
    order, occupied, _, _, _ = _RUNS[run]
    return f"2×3 (A1–B3), {order}; occupied: {_list(sorted(occupied))}"


def _serials(run):
    _, _, start, void, _ = _RUNS[run]
    return f"start {start}; void serials: {_list(sorted(void))}"


def _traverse(order):
    if order == "column-major":
        for col in _COLUMNS:
            for row in _ROWS:
                yield f"{row}{col}"
    else:
        for index, row in enumerate(_ROWS):
            cols = (
                reversed(_COLUMNS)
                if order == "serpentine rows" and index % 2
                else _COLUMNS
            )
            for col in cols:
                yield f"{row}{col}"


def _assign(run):
    order, occupied, serial, void, _ = _RUNS[run]
    cells, skipped_cells, skipped_serials = {}, [], []
    for cell in _traverse(order):
        if cell in occupied:
            skipped_cells.append(cell)
            continue
        while serial in void:
            skipped_serials.append(serial)
            serial += 1
        cells[cell] = serial
        serial += 1
    return cells, skipped_cells, skipped_serials


def _preview(run):
    assigned, cells, serials = _assign(run)
    mapping = _list(f"{cell}={serial}" for cell, serial in assigned.items())
    return f"{_RUNS[run][0]}: {mapping}; occupied cells bypassed: {_list(cells)}; void serials passed: {_list(serials)}"


def _compare(run, proof):
    owner, printed = _PROOFS[proof]
    if run != owner:
        return "staging proof belongs to another run"
    expected, _, _ = _assign(run)
    differences = [
        f"{cell} expected {expected.get(cell, 'blank')}, staged {printed.get(cell, 'blank')}"
        for cell in _CELLS
        if expected.get(cell) != printed.get(cell)
    ]
    return (
        "; ".join(differences)
        if differences
        else "staged cell assignments match the preview"
    )


def _cases(rng, count, *, verify=False):
    for index, job in enumerate(rng.sample(tuple(_JOBS), count)):
        run = _JOBS[job]
        proof = _RUNS[run][4]
        if verify and index < count // 5:
            proof = rng.choice(tuple(other for other in _PROOFS if other != proof))
        yield {"job": job, "run": run, "proof": proof}


J = Parameter(("job", "print_order"))
R = Parameter(("run", "numbering_run"))
P = Parameter(("proof", "staging_export"))
SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("find", _find),
        ("cells", _cells),
        ("serials", _serials),
        ("preview", _preview),
        ("compare", _compare),
    )
}

SCHEMA = Schema(
    id="print_label_serial_sequence_preview",
    offer_all_tools=True,
    tools=(
        Tool(
            "find",
            ("find_numbering_run", "read_job_serial_ref"),
            (
                "Find the numbering run ID for a job.",
                "Read a job's serial assignment reference.",
            ),
            (J,),
        ),
        Tool(
            "cells",
            ("inspect_sheet_cells", "list_cell_occupancy"),
            (
                "Read grid size, traversal and occupied cells.",
                "Show the sheet order and unavailable positions.",
            ),
            (R,),
        ),
        Tool(
            "serials",
            ("read_serial_exclusions", "inspect_number_pool"),
            (
                "Read the first candidate and void serials.",
                "List the starting number and serial exclusions.",
            ),
            (R,),
        ),
        Tool(
            "preview",
            ("preview_serial_cells", "draft_sheet_numbering"),
            (
                "Map available numbers to free cells in traversal order without consuming either.",
                "Preview cell-to-serial assignments and report both kinds of skips.",
            ),
            (R,),
        ),
        Tool(
            "compare",
            ("compare_staged_serials", "audit_staged_cell_numbers"),
            (
                "Compare a staging export's cell map with the computed preview.",
                "Verify a staged proof independently against planned numbering.",
            ),
            (R, P),
        ),
    ),
    tasks=(
        Task(
            "ticket_preview",
            (
                (
                    User(
                        (
                            "Preview the serial layout on {job}, including cells and serials you skip. Don't reserve or print anything.",
                            "For {job}, where would the next label numbers go? Keep the cells and serial pool untouched.",
                            "Give me a dry run for {job} in sheet order. Make it clear which skips are cells and which are numbers.",
                        )
                    ),
                    Call("find", job="{job}", save_as="refs"),
                    Call("preview", run="{refs.run}"),
                    Assistant(("Preview only — {result}. Nothing consumed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "run_preview",
            (
                (
                    User(
                        (
                            "Show the serial assignment preview for run {run} without consuming anything.",
                            "Dry-run {run}; map numbers to free cells in sheet order and show what was skipped.",
                            "Preview where {run}'s numbers would land. Do not commit the numbering.",
                        )
                    ),
                    Call("preview", run="{run}"),
                    Assistant(("No numbers or cells used: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_occupied",
            (
                (
                    User(
                        (
                            "Show me the grid, traversal and blocked cells on {run}; no numbers yet.",
                            "Read the sheet occupancy and cell order for {run} without assigning serials.",
                            "How is the sheet laid out and which slots are already taken on {run}?",
                        )
                    ),
                    Call("cells", run="{run}"),
                    Assistant(("Sheet: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_voids",
            (
                (
                    User(
                        (
                            "Read the starting number and void serials for {run}; don't assign them.",
                            "Which serial numbers are void on {run}, and where does numbering start?",
                            "Give me the number pool settings for {run}. I don't need the sheet layout.",
                        )
                    ),
                    Call("serials", run="{run}"),
                    Assistant(("Number pool: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_staging_proof",
            (
                (
                    User(
                        (
                            "Does staging proof {proof} match the expected cell numbers for {run}?",
                            "Check the staged cell assignments in {proof} against run {run} without reserving anything.",
                            "Compare the sheet export {proof} to the numbering preview for {run}. Call out any mismatched cells.",
                        )
                    ),
                    Call("compare", run="{run}", proof="{proof}"),
                    Assistant(("Staging check: {result}.",)),
                ),
            ),
            partial(_cases, verify=True),
        ),
    ),
)
