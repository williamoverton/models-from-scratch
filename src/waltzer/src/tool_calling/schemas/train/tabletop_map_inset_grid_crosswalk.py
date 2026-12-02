"""Crosswalk printed inset tiles to the main grid of a tabletop game."""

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


def _cells(tile, chart):
    scale = chart["scale"]
    left = tile["x"] * scale + chart["dx"]
    bottom = tile["y"] * scale + chart["dy"]
    return tuple(
        f"{col},{row}"
        for row in range(bottom // 10, (bottom + scale - 1) // 10 + 1)
        for col in range(left // 10, (left + scale - 1) // 10 + 1)
    )


def _folios():
    rng = Random(23891)
    for number in rng.sample(range(1000, 9900), 900):
        rev = rng.choice(("Oak", "Moss", "Fern"))
        old = rng.choice(tuple(name for name in ("Oak", "Moss", "Fern") if name != rev))
        tile = {"rev": rev, "x": rng.randrange(1, 9), "y": rng.randrange(1, 9)}
        chart = {
            "rev": rng.choice((rev, rev, rev, rev, old)),
            "scale": rng.choice((1, 2, 3, 5)),
            "dx": rng.randrange(21),
            "dy": rng.randrange(21),
            "ref": f"C{rng.randrange(100, 999)}",
        }
        cells = _cells(tile, chart)
        col, row = map(int, cells[0].split(","))
        # A printed crosswalk is a separate transcription; it can misplace a column or be from an old run.
        plate = {
            "rev": rng.choice((rev, rev, rev, rev, old)),
            "cell": f"{col + rng.choice((0, 0, 0, 1))},{row}",
            "ref": f"I{rng.randrange(100, 999)}",
        }
        yield f"J{number}", (tile, chart, plate)


FOLIOS = dict(_folios())


def _tile(folio):
    return FOLIOS[folio][0]


def _chart(folio, revision):
    chart = FOLIOS[folio][1]
    return (
        chart
        if chart["rev"] == revision
        else {"available": "no", "filed_rev": chart["rev"]}
    )


def _plate(folio):
    return FOLIOS[folio][2]


def _outcome(folio):
    tile, chart, plate = FOLIOS[folio]
    if chart["rev"] != tile["rev"]:
        return "no_conversion"
    cells = _cells(tile, chart)
    if len(cells) > 1:
        return "overlap"
    if plate["rev"] != tile["rev"]:
        return "wrong_revision"
    return "filed" if cells[0] == plate["cell"] else "different_cell"


def _file(folio, cell, chart_ref, plate_ref):
    _, chart, plate = FOLIOS[folio]
    if _outcome(folio) != "filed" or (cell, chart_ref, plate_ref) != (
        plate["cell"],
        chart["ref"],
        plate["ref"],
    ):
        return {"status": "not filed"}
    return {"status": "filed", "cell": cell}


def _registry(folio):
    chart = FOLIOS[folio][1]
    return {"revision": chart["rev"], "ref": chart["ref"]}


def _cases(rng, count, *, outcome=None):
    pool = [folio for folio in FOLIOS if outcome is None or _outcome(folio) == outcome]
    for _ in range(count):
        folio = rng.choice(pool)
        tile, chart, _ = FOLIOS[folio]
        yield {"folio": folio, "cells": "; ".join(_cells(tile, chart))}


FOLIO = Parameter(("folio", "inset_file"))
TILE = Call("tile", folio="{folio}", save_as="tile")
CHART = Call("chart", folio="{folio}", revision="{tile.rev}", save_as="chart")
PLATE = Call("plate", folio="{folio}", save_as="proof")
LINK = User(
    (
        "File the main cell for {folio}'s inset tile only if its revision converts to one cell and the printed crosswalk agrees.",
        "Link {folio}'s inset tile to the main map. Require a single cell with positive-area overlap and a matching same-revision plate.",
        "For {folio}, save a crosswalk entry only if the tile maps wholly to one main cell and a plate for that revision confirms it.",
    )
)


def _link_task(outcome):
    trace = (LINK, TILE, CHART)
    if outcome not in ("no_conversion", "overlap"):
        trace += (PLATE,)
    if outcome == "filed":
        trace += (
            Call(
                "file",
                folio="{folio}",
                cell="{proof.cell}",
                chart_ref="{chart.ref}",
                plate_ref="{proof.ref}",
            ),
        )
    reply = {
        "no_conversion": "Only {chart.filed_rev} has a conversion filed, not {tile.rev}. No link.",
        "overlap": "The tile covers parts of these main cells: {cells}. No link.",
        "wrong_revision": "The plate is {proof.rev}, not {tile.rev}. No link.",
        "different_cell": "The conversion gives {cells}, but the plate lists {proof.cell}. No link.",
        "filed": "Main cell {result.cell}: link {result.status}.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="tabletop_map_inset_grid_crosswalk",
    offer_all_tools=True,
    tools=(
        Tool(
            "tile",
            ("read_inset_tile", "get_inset_square"),
            (
                "Read unit tile lower-left x,y and revision.",
                "Get a 1×1 inset tile's origin and revision.",
            ),
            (FOLIO,),
        ),
        Tool(
            "chart",
            ("read_crosswalk_transform", "get_inset_conversion"),
            (
                "Read main=scale×inset+offset. Main cells are 10-unit squares, labeled zero-based col,row.",
                "Get revision scale and x/y offsets applied after scaling. Main grid cells are 10 units, zero-based col,row.",
            ),
            (FOLIO, Parameter(("revision", "tile_rev"))),
        ),
        Tool(
            "plate",
            ("read_crosswalk_plate", "get_printed_main_cell"),
            (
                "Read the independent printed cell and revision.",
                "Look up the main cell printed on the crosswalk plate.",
            ),
            (FOLIO,),
        ),
        Tool(
            "registry",
            ("list_conversion_revision", "get_chart_catalog_entry"),
            (
                "Read which conversion revision is filed, without opening it.",
                "Check the catalog for the conversion revision.",
            ),
            (FOLIO,),
        ),
        Tool(
            "file",
            ("file_inset_link", "record_main_cell_link"),
            (
                "File a sole main cell with chart and corroborating plate refs.",
                "Record one confirmed practice crosswalk link.",
            ),
            (
                FOLIO,
                Parameter(("cell", "main_cell")),
                Parameter(("chart_ref", "conversion_id")),
                Parameter(("plate_ref", "print_id")),
            ),
        ),
    ),
    tasks=(
        *(
            _link_task(outcome)
            for outcome in (
                "no_conversion",
                "overlap",
                "wrong_revision",
                "different_cell",
                "filed",
            )
        ),
        Task(
            "tile_only",
            (
                (
                    User(
                        (
                            "What's the inset tile's origin and revision for {folio}?",
                            "Read the raw inset square in {folio}.",
                            "Locate {folio}'s tile in inset units; don't convert it.",
                        )
                    ),
                    TILE,
                    Assistant(
                        ("Revision {tile.rev}: unit tile at ({tile.x}, {tile.y}).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog_only",
            (
                (
                    User(
                        (
                            "Which conversion revision is on file for {folio}?",
                            "Check {folio}'s conversion catalog entry.",
                            "What revision does {folio}'s chart catalog list? No need to open the chart.",
                        )
                    ),
                    Call("registry", folio="{folio}"),
                    Assistant(
                        ("The catalog lists {result.revision}, chart {result.ref}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_only",
            (
                (
                    User(
                        (
                            "What main cell was printed for {folio}?",
                            "Read the cell on {folio}'s plate without validating it.",
                            "Quote {folio}'s printed crosswalk cell and revision; no filing.",
                        )
                    ),
                    PLATE,
                    Assistant(("Plate {proof.ref} ({proof.rev}) lists {proof.cell}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "tile": (direct_case, _tile),
    "chart": (direct_case, _chart),
    "plate": (direct_case, _plate),
    "registry": (direct_case, _registry),
    "file": (direct_case, _file),
}
