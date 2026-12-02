"""Resolve contact-sheet cells without assuming an offset or orientation."""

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
    rng = Random(7119)
    records = {}
    for number in rng.sample(range(10000, 99000), 384):
        origin = rng.randrange(2)
        left = origin + rng.randrange(3)
        right = left + rng.randrange(2, 5)
        step = rng.choice((-1, 1))
        anchor_cell = rng.randint(left, right)
        physical_anchor = rng.randrange(12, 59)
        anchor_frame = physical_anchor + rng.choice((0, 0, 0, 0, 0, -1, 1))
        alternate = (
            anchor_frame + rng.choice((-2, -1, 1, 2)) if rng.randrange(5) == 0 else None
        )
        labels = {}
        for cell in range(left, right + 1):
            offset = (cell - anchor_cell) * step
            error = rng.choice((0, 0, 0, 0, -1, 1, None))
            labels[cell] = None if error is None else physical_anchor + offset + error
        records[f"C{number}"] = {
            "origin": origin,
            "left": left,
            "right": right,
            "step": step,
            "anchor_cell": anchor_cell,
            "anchor_frame": anchor_frame,
            "alternate": alternate,
            "labels": labels,
        }
    return records


SHEETS = _fixtures()


def _geometry(sheet):
    row = SHEETS[sheet]
    return {
        "origin": row["origin"],
        "cells": f"{row['left']}–{row['right']}",
        "direction": "increasing" if row["step"] == 1 else "reversed",
        "registration": f"{sheet}/strip",
    }


def _anchors(sheet):
    row = SHEETS[sheet]
    marks = [row["anchor_frame"]]
    if row["alternate"] is not None:
        marks.append(row["alternate"])
    return {"cell": row["anchor_cell"], "marks": "/".join(map(str, marks))}


def _map_cell(registration, cell):
    row = SHEETS[registration.removesuffix("/strip")]
    cell = int(cell)
    if not row["left"] <= cell <= row["right"]:
        return {"frame": None, "finding": "cell outside the registered strip segment"}
    offset = (cell - row["anchor_cell"]) * row["step"]
    frame = row["anchor_frame"] + offset
    if row["alternate"] is not None:
        return {
            "frame": None,
            "finding": f"conflicting anchors map to {frame} or {row['alternate'] + offset}",
        }
    return {"frame": frame, "finding": f"frame {frame}"}


def _compare(registration, cell):
    mapped = _map_cell(registration, cell)
    observed = SHEETS[registration.removesuffix("/strip")]["labels"].get(int(cell))
    expected = mapped["frame"]
    if expected is None:
        status = "mapping unresolved"
    elif observed is None:
        status = "no sleeve label read"
    elif observed != expected:
        status = "mismatch"
    else:
        status = "match"
    return {
        "status": status,
        "mapped": mapped["finding"],
        "sleeve": observed,
        "frame": expected,
    }


def _record(registration, cell, frame):
    proof = _compare(registration, cell)
    if proof["status"] != "match" or frame != str(proof["frame"]):
        return {"status": "not recorded"}
    return {"status": "recorded"}


def _cases(rng, count, *, ready=None):
    sheets = tuple(SHEETS)
    covered_cells = sorted(
        {
            cell
            for row in SHEETS.values()
            for cell in range(row["left"], row["right"] + 1)
        }
    )
    while count:
        sheet = rng.choice(sheets)
        row = SHEETS[sheet]
        cell = str(
            rng.choice(
                [
                    cell
                    for cell in covered_cells
                    if row["origin"] <= cell <= row["right"] + 1
                ]
            )
        )
        registration = f"{sheet}/strip"
        if (
            ready is not None
            and (_compare(registration, cell)["status"] == "match") != ready
        ):
            continue
        yield {"sheet": sheet, "registration": registration, "cell": cell}
        count -= 1


SHEET = Parameter(("sheet", "contact_sheet"))
REG = Parameter(("registration", "strip_entry"))
CELL = Parameter(("cell", "sheet_cell"))
SAVE = User(
    (
        "Save the frame link for cell {cell} on {sheet} only if the strip mapping is unique and the sleeve label agrees.",
        "On {sheet}, link cell {cell} only after the registered strip and physical label both identify the same frame.",
        "Record a crosswalk entry for {sheet}, cell {cell}, if the mapping is confirmed by a matching sleeve read; otherwise leave it alone.",
    )
)
PROOF = (
    Call("geometry", save_as="layout", sheet="{sheet}"),
    Call(
        "compare", save_as="proof", registration="{layout.registration}", cell="{cell}"
    ),
)

SCHEMA = Schema(
    id="photo_scan_contact_sheet_frame_crosswalk",
    tools=(
        Tool(
            "geometry",
            ("read_sheet_segment", "strip_layout"),
            (
                "Read numbered cell origin, crop and direction.",
                "Find registered segment and its visible cell span.",
            ),
            (SHEET,),
        ),
        Tool(
            "anchors",
            ("read_frame_anchors", "strip_anchor_marks"),
            (
                "Read frame numbers transcribed at the anchor cell.",
                "Look up registration anchor marks, including disagreements.",
            ),
            (SHEET,),
        ),
        Tool(
            "map",
            ("map_contact_cell", "resolve_cell_frame"),
            (
                "Map one cell using registered anchors and direction.",
                "Resolve the frame in a strip segment without extrapolating.",
            ),
            (REG, CELL),
        ),
        Tool(
            "compare",
            ("compare_sleeve_label", "verify_strip_crosswalk"),
            (
                "Check a mapped cell against an independent sleeve reading.",
                "Compare strip registration and physical frame label.",
            ),
            (REG, CELL),
        ),
        Tool(
            "record",
            ("save_frame_link", "record_sheet_crosswalk"),
            (
                "Save a confirmed cell-to-frame crosswalk entry.",
                "Record only a unique mapping corroborated by the sleeve.",
            ),
            (REG, CELL, Parameter(("frame", "film_frame"))),
        ),
    ),
    tasks=(
        Task(
            "geometry",
            (
                (
                    User(
                        (
                            "What's the numbering origin, crop and direction on {sheet}?",
                            "Inspect {sheet}'s strip layout: where do cell numbers start, what is covered, and which direction do frames run?",
                            "For {sheet}, tell me the numbering base, registered cell span and strip orientation.",
                        )
                    ),
                    Call("geometry", sheet="{sheet}"),
                    Assistant(
                        (
                            "Numbering begins at {result.origin}; registered cells {result.cells}; frame order {result.direction}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "anchors",
            (
                (
                    User(
                        (
                            "What physical frame numbers are transcribed at the anchor cell on {sheet}?",
                            "Find the frame anchor on {sheet}, including any competing transcription.",
                            "Read the anchor marks for {sheet}; don't calculate a different cell yet.",
                        )
                    ),
                    Call("anchors", sheet="{sheet}"),
                    Assistant(
                        (
                            "Anchor cell {result.cell}; transcribed frame mark(s): {result.marks}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "map_cell",
            (
                (
                    User(
                        (
                            "Using registration {registration}, what frame is in cell {cell}? Leave it unresolved if ambiguous.",
                            "Translate cell {cell} in {registration} to a frame if the registered strip supports it.",
                            "Read the registered frame mapping for {registration}, cell {cell}. Don't shift an uncertain cell.",
                        )
                    ),
                    Call("map", registration="{registration}", cell="{cell}"),
                    Assistant(
                        ("Registered mapping for cell {cell}: {result.finding}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Does cell {cell} in {registration} match the independently read sleeve label?",
                            "Cross-check registration {registration} at cell {cell} against its physical label read.",
                            "Independently verify the mapping at {registration}, cell {cell}; don't edit the entry.",
                        )
                    ),
                    Call("compare", registration="{registration}", cell="{cell}"),
                    Assistant(
                        (
                            "Registration: {result.mapped}. Independent sleeve read: {result.sleeve}. Verification: {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "save_confirmed",
            (
                (
                    SAVE,
                    *PROOF,
                    Call(
                        "record",
                        registration="{layout.registration}",
                        cell="{cell}",
                        frame="{proof.frame}",
                    ),
                    Assistant(
                        (
                            "Crosswalk {result.status}: cell {cell} → frame {proof.frame}, confirmed by the sleeve label.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=True),
        ),
        Task(
            "hold_unconfirmed",
            (
                (
                    SAVE,
                    *PROOF,
                    Assistant(
                        (
                            "No link saved: {proof.status}. Registration: {proof.mapped}; sleeve read: {proof.sleeve}.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "geometry": (direct_case, _geometry),
    "anchors": (direct_case, _anchors),
    "map": (direct_case, _map_cell),
    "compare": (direct_case, _compare),
    "record": (direct_case, _record),
}
