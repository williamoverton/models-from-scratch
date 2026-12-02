"""Project parent-sheet grain onto a swatch only with a retained-edge reference."""

from dataclasses import dataclass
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


_EDGE_AXIS = {"north": "E-W", "south": "E-W", "east": "N-S", "west": "N-S"}
_OTHER_SIDE = {"A": "B", "B": "A"}


@dataclass(frozen=True)
class Cut:
    parent: str
    receipt: str
    cut_size: str
    parent_size: str
    edge: str
    side: str
    grain_axis: str
    bench_side: str
    released: bool


def _grain_side(record):
    if (
        record.edge not in _EDGE_AXIS
        or record.side not in _OTHER_SIDE
        or record.grain_axis == "unknown"
    ):
        return None
    if _EDGE_AXIS[record.edge] == record.grain_axis:
        return record.side
    return _OTHER_SIDE[record.side]


def _records():
    rng = Random(719612)
    routes = [
        route
        for route in (
            "save",
            "released",
            "no_edge",
            "no_side",
            "no_grain",
            "agree",
            "disagree",
        )
        for _ in range(240)
    ]
    rng.shuffle(routes)
    ids = iter(rng.sample(range(0x10000, 0x100000), 3 * len(routes)))
    for route in routes:
        swatch, parent, receipt = (f"{next(ids):05X}" for _ in range(3))
        a, b = rng.sample(range(40, 181, 5), 2)
        east_west, north_south = rng.sample(
            (450, 500, 520, 640, 700, 720, 760, 900, 1020), 2
        )
        edge, side, axis = (
            rng.choice(tuple(_EDGE_AXIS)),
            rng.choice(tuple(_OTHER_SIDE)),
            rng.choice(("E-W", "N-S")),
        )
        implied = side if _EDGE_AXIS[edge] == axis else _OTHER_SIDE[side]
        bench = _OTHER_SIDE[implied] if route == "disagree" else implied
        yield (
            swatch,
            Cut(
                parent,
                receipt,
                f"A {a} mm, B {b} mm",
                f"E-W {east_west} mm, N-S {north_south} mm",
                "unknown" if route == "no_edge" else edge,
                "unknown" if route == "no_side" else side,
                "unknown" if route == "no_grain" else axis,
                bench,
                route == "released",
            ),
        )


_CUTS = dict(_records())
_PARENTS = {record.parent: record for record in _CUTS.values()}
_RECEIPTS = {record.receipt: (swatch, record) for swatch, record in _CUTS.items()}


def _cut(swatch):
    record = _CUTS[swatch]
    return {
        "size": record.cut_size,
        "parent": record.parent,
        "retained_edge": record.edge,
        "retaining_side": record.side,
    }


def _sheet(parent):
    record = _PARENTS[parent]
    return {"size": record.parent_size, "grain_axis": record.grain_axis}


def _bench(swatch):
    return {"grain_side": _CUTS[swatch].bench_side}


def _preview(swatch, grain_side):
    record = _CUTS[swatch]
    if grain_side != _grain_side(record):
        return {"status": "unsupported grain side"}
    if record.released:
        return {"status": "released cut ticket is read-only"}
    return {"status": "ready", "receipt": record.receipt}


def _save(receipt):
    swatch, record = _RECEIPTS[receipt]
    side = _grain_side(record)
    if side is None or record.released:
        return {"status": "refused"}
    return {"status": "saved", "swatch": swatch, "grain_side": side}


def _cases(rng, count, *, route=None):
    eligible = []
    for swatch, record in _CUTS.items():
        side = _grain_side(record)
        if not (
            route is None
            or route == "no_edge"
            and record.edge == "unknown"
            or route == "no_side"
            and record.side == "unknown"
            or route == "no_grain"
            and record.grain_axis == "unknown"
            or route == "released"
            and record.released
            or route == "save"
            and side
            and not record.released
            or route == "agree"
            and side == record.bench_side
            or route == "disagree"
            and side
            and side != record.bench_side
            or route == "inconclusive"
            and side is None
        ):
            continue
        case = {"swatch": swatch, "parent": record.parent, "grain_side": side}
        if side is None:
            if record.edge == "unknown":
                case["missing"] = "the original parent edge isn't recorded"
            elif record.side == "unknown":
                case["missing"] = (
                    "the swatch side retaining the parent edge isn't recorded"
                )
            else:
                case["missing"] = "the parent grain axis isn't recorded"
        eligible.append(case)
    return rng.sample(eligible, count)


_SWATCH = Parameter(("swatch", "cut_ref"))
_PARENT = Parameter(("parent", "sheet_ref"))
_CUT = Call("cut", swatch="{swatch}", save_as="cut")
_SHEET = Call("sheet", parent="{cut.parent}", save_as="sheet")
_BENCH = Call("bench", swatch="{swatch}", save_as="bench")
_UPDATE = User(
    (
        "For swatch {swatch}, save which cut side runs with the grain only if the retained edge and parent grain establish it and the preview is ready. Otherwise report why.",
        "Use the retained parent edge and sheet grain to record grain along side A or B on {swatch}. Save only when both are known and preview clears it.",
        "Update the grain side for {swatch} only from an explicit retained-edge reference and known parent grain, with a ready preview. Don't infer from size alone.",
    )
)
_AUDIT = User(
    (
        "Does the bench grain test on {swatch} agree with the retained-edge projection from the parent sheet? Don't edit the ticket.",
        "Audit {swatch}: compare the measured grain side with what the cut and parent grain imply. Just report the comparison.",
        "Cross-check grain direction on {swatch} from the bench and the cut/parent records. Tell me if these two checks agree.",
    )
)


def _update(route):
    steps = (_UPDATE, _CUT)
    if route == "no_edge":
        return (
            *steps,
            Assistant(
                (
                    "Side {cut.retaining_side} has the retained edge, but the ticket doesn't identify which parent edge it was. Grain orientation is unknown; no entry was saved.",
                )
            ),
        )
    if route == "no_side":
        return (
            *steps,
            Assistant(
                (
                    "The {cut.retained_edge} parent edge is named, but the ticket doesn't say which swatch side retains it. Grain orientation is unknown; no entry was saved.",
                )
            ),
        )
    steps += (_SHEET,)
    if route == "no_grain":
        return (
            *steps,
            Assistant(
                (
                    "The cut tracks the {cut.retained_edge} edge on side {cut.retaining_side}, but parent grain is unknown. No entry was saved.",
                )
            ),
        )
    steps += (
        Call(
            "preview", swatch="{swatch}", grain_side="{grain_side}", save_as="preview"
        ),
    )
    if route == "released":
        return (
            *steps,
            Assistant(
                (
                    "The records imply grain along side {grain_side}, but preview says the released ticket is read-only. No entry was saved.",
                )
            ),
        )
    return (
        *steps,
        Call("save", receipt="{preview.receipt}"),
        Assistant(
            (
                "Saved grain parallel to side {result.grain_side} for {result.swatch} ({cut.size}).",
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("cut", _cut),
        ("sheet", _sheet),
        ("bench", _bench),
        ("preview", _preview),
        ("save", _save),
    )
}

SCHEMA = Schema(
    id="paper_swatch_cut_size_parent_sheet",
    offer_all_tools=True,
    tools=(
        Tool(
            "cut",
            ("read_swatch_cut_ticket", "cut_size_edge_record"),
            (
                "Read A/B cut dimensions, parent sheet and the retained-edge reference.",
                "Find cut size and which cut side retains a parent-sheet edge.",
            ),
            (_SWATCH,),
        ),
        Tool(
            "sheet",
            ("read_parent_sheet", "parent_dimensions_grain"),
            (
                "Read parent sheet dimensions by axis and the grain axis.",
                "Look up a parent sheet's original size and recorded grain.",
            ),
            (_PARENT,),
        ),
        Tool(
            "bench",
            ("read_grain_test", "bench_grain_observation"),
            (
                "Read the physically measured grain side from the bench test.",
                "Get the swatch's independent grain test result.",
            ),
            (_SWATCH,),
        ),
        Tool(
            "preview",
            ("preview_cut_grain", "validate_grain_side"),
            (
                "Check the A/B grain-side entry without saving.",
                "Preview a swatch grain assignment; issue a receipt if eligible.",
            ),
            (_SWATCH, Parameter(("grain_side", "parallel_cut_side"))),
        ),
        Tool(
            "save",
            ("save_cut_grain", "apply_grain_preview"),
            (
                "Commit the grain-side entry from an eligible receipt.",
                "Save a validated cut grain orientation by its preview receipt.",
            ),
            (Parameter(("receipt", "preview_ref")),),
        ),
    ),
    tasks=(
        *(
            Task(route, (_update(route),), partial(_cases, route=route))
            for route in ("save", "released", "no_edge", "no_side", "no_grain")
        ),
        *(
            Task(
                route,
                ((_AUDIT, _BENCH, _CUT, _SHEET, Assistant((reply,))),),
                partial(_cases, route=route),
            )
            for route, reply in (
                (
                    "agree",
                    "They agree: the cut and parent imply side {grain_side}, and the bench measured side {bench.grain_side}.",
                ),
                (
                    "disagree",
                    "They disagree: the cut and parent imply side {grain_side}, but the bench measured side {bench.grain_side}.",
                ),
                (
                    "inconclusive",
                    "The bench measured grain along side {bench.grain_side}. I can't compare that with the parent-sheet projection because {missing}.",
                ),
            )
        ),
        Task(
            "cut_ticket",
            (
                (
                    User(
                        (
                            "Read the cut size and retained edge on swatch {swatch}. Don't infer the grain.",
                            "What exactly is on the cut ticket for {swatch}?",
                            "Find A/B dimensions and the parent-edge reference for swatch {swatch}, cut record only.",
                        )
                    ),
                    _CUT,
                    Assistant(
                        (
                            "Cut size {cut.size}; parent {cut.parent}; retained edge {cut.retained_edge}; retaining side {cut.retaining_side}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "parent_sheet",
            (
                (
                    User(
                        (
                            "What are the original dimensions and grain axis on parent sheet {parent}?",
                            "Read parent sheet {parent}, not the swatch cut ticket.",
                            "Pull the recorded sheet size by axis and grain direction for {parent}.",
                        )
                    ),
                    Call("sheet", parent="{parent}"),
                    Assistant(
                        ("Parent size {result.size}; grain axis {result.grain_axis}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
