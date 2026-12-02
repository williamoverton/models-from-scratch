"""Compare a decorative paper print's cut marks with scoped sheet records."""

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


def _archive():
    rng = Random(5083)
    shapes = (
        "wave",
        "V nick",
        "square nick",
        "paired notch",
        "bevel",
        "round nick",
        "scallop",
        "step",
        "rounded tab",
        "square tab",
    )
    edges = tuple(
        f"{width / 4:g} mm {shape}" for shape, width in product(shapes, range(4, 24))
    )
    routes = list(
        product(("single", "single_partial", "multiple", "none", "exact_tie"), edges)
    )
    rng.shuffle(routes)
    ids = iter(rng.sample(range(1000, 9999), len(routes) * 5))
    slots = ("upper left", "upper right", "lower left", "lower right")
    copies, registers, by_sheet, rows = {}, {}, {}, []
    for route, edge in routes:
        copy, register, a, b, c = (f"E{next(ids)}" for _ in range(5))
        different = rng.choice([mark for mark in edges if mark != edge])
        slot, other_slot = rng.sample(slots, 2)
        known = slot if route in ("single", "none", "exact_tie") else "unrecorded"
        copies[copy] = {"edge": edge, "slot": known}
        a_edge = different if route == "none" else edge
        b_edge = different if route == "single_partial" else edge
        sheets = (
            (a, a_edge, slot),
            (b, b_edge, slot if route == "exact_tie" else other_slot),
            (c, different, rng.choice(slots)),
        )
        scope = rng.choice(
            ("mounted examples only", "annotated leaves only", "digitized sheets only")
        )
        registers[register] = (scope, sheets)
        by_sheet.update(
            {
                sheet: {"edge": mark, "slot": position}
                for sheet, mark, position in sheets
            }
        )
        rows.append(
            dict(
                copy=copy,
                register=register,
                sheet=a,
                edge=edge,
                slot=known,
                route=route,
            )
        )
    return copies, registers, by_sheet, rows


_COPIES, _REGISTERS, _SHEETS, _ROWS = _archive()


def _cases(rng, count, *, route=None):
    return rng.sample(
        [row for row in _ROWS if route is None or row["route"] == route], count
    )


def _copy(copy):
    return _COPIES[copy]


def _scope(register):
    scope, sheets = _REGISTERS[register]
    return {"scope": scope, "indexed": len(sheets)}


def _sheet(sheet):
    return _SHEETS[sheet]


def _search(register, edge, slot):
    scope, sheets = _REGISTERS[register]
    candidates = [
        f"{sheet} ({position})"
        for sheet, mark, position in sheets
        if mark == edge and (slot == "unrecorded" or position == slot)
    ]
    return {"scope": scope, "candidates": ", ".join(candidates) or "none"}


FIND = User(
    (
        "Could copy {copy} come from a sheet in register {register}? Compare the copy's recorded edge and slot exactly; if the slot is missing, report edge candidates and search scope. Don't link it.",
        "Use the cut marks and any recorded position for {copy} to find candidates in {register}. List partial matches when no slot was recorded, and limit the conclusion to that register.",
        "Look up sheet candidates for paper copy {copy} in {register}. Match the observed edge and use the slot if recorded. Keep the archive unchanged and say what the search covered.",
    )
)
COPY = Call("copy", copy="{copy}", save_as="marks")
SEARCH = Call("search", register="{register}", edge="{marks.edge}", slot="{marks.slot}")


def _compare(route, answer):
    return Task(
        route,
        ((FIND, COPY, SEARCH, Assistant((answer,))),),
        partial(_cases, route=route),
    )


REGISTER = Parameter(("register", "sheet_index"))
PRINT = Parameter(("copy", "paper_cutout"))
SIMULATIONS = {
    "copy": (direct_case, _copy),
    "scope": (direct_case, _scope),
    "sheet": (direct_case, _sheet),
    "search": (direct_case, _search),
}
SCHEMA = Schema(
    id="museum_badge_archive_cut_edge_sheet_membership",
    offer_all_tools=True,
    tools=(
        Tool(
            "copy",
            ("read_cutout_marks", "copy_edge_observation"),
            (
                "Read a loose copy's observed cut edge and recorded slot.",
                "Get a paper copy's edge and position, including missing values.",
            ),
            (PRINT,),
        ),
        Tool(
            "scope",
            ("read_sheet_index_scope", "register_coverage"),
            (
                "Read which sheets a register covers and how many.",
                "Get the indexed sheet scope without testing membership.",
            ),
            (REGISTER,),
        ),
        Tool(
            "sheet",
            ("read_sheet_edge_entry", "sheet_reference_marks"),
            (
                "Read one known sheet's indexed edge and position.",
                "Get the recorded reference marks for a specified sheet.",
            ),
            (Parameter(("sheet", "reference_sheet")),),
        ),
        Tool(
            "search",
            ("match_indexed_cut_edges", "search_sheet_candidates"),
            (
                "Find exact edge and slot matches in a register; use unrecorded for edge-only search.",
                "Return scoped candidates by exact edge and position, or by edge if position is unrecorded.",
            ),
            (
                REGISTER,
                Parameter(("edge", "cut_mark")),
                Parameter(("slot", "position")),
            ),
        ),
        Tool(
            "link",
            ("file_confirmed_sheet_link", "attach_copy_to_sheet"),
            (
                "File an authorized copy-to-sheet attribution.",
                "Record a confirmed parent sheet, not an edge-only candidate.",
            ),
            (PRINT, Parameter(("sheet", "parent_sheet"))),
        ),
    ),
    tasks=(
        _compare(
            "single",
            "One exact edge-and-position candidate: {result.candidates}. Scope: {result.scope}. This isn't a catalog attribution.",
        ),
        _compare(
            "single_partial",
            "One edge-only candidate: {result.candidates}. The slot is missing, so membership is unresolved. Scope: {result.scope}.",
        ),
        _compare(
            "multiple",
            "Edge-only candidates: {result.candidates}. There is no recorded slot to narrow them down. Scope: {result.scope}.",
        ),
        _compare(
            "none",
            "No match for {marks.edge} at {marks.slot} in this index ({result.scope}). This doesn't rule out unindexed sheets.",
        ),
        _compare(
            "exact_tie",
            "Exact edge-and-slot matches: {result.candidates}. The evidence doesn't distinguish them. Scope: {result.scope}.",
        ),
        Task(
            "scope_only",
            (
                (
                    User(
                        (
                            "How much of the sheet archive does register {register} cover? Don't run a match.",
                            "Check the scope and sheet count of {register} before I use it for edge searches.",
                            "What subset and how many sheets are indexed in {register}?",
                        )
                    ),
                    Call("scope", register="{register}"),
                    Assistant(("{result.scope}; {result.indexed} indexed sheets.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "known_sheet_marks",
            (
                (
                    User(
                        (
                            "Read the edge and position recorded for reference sheet {sheet}.",
                            "What are the indexed reference marks on sheet {sheet}? I don't have an identified loose copy to link.",
                            "Get the sheet-side evidence for {sheet} without attributing a cutout.",
                        )
                    ),
                    Call("sheet", sheet="{sheet}"),
                    Assistant(("{sheet}: {result.edge} at {result.slot}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "supplied_marks",
            (
                (
                    User(
                        (
                            "Search {register} for edge '{edge}', slot '{slot}' (if unrecorded, use just the edge). Give the index matches and scope only.",
                            "I transcribed edge '{edge}' and position '{slot}'. Which entries match in {register}? An unrecorded position is not a filter.",
                            "Run a candidate search in {register}, exact edge '{edge}', slot '{slot}' unless unrecorded. Don't file links.",
                        )
                    ),
                    Call("search", register="{register}", edge="{edge}", slot="{slot}"),
                    Assistant(
                        (
                            "Index candidates: {result.candidates}. Scope: {result.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
