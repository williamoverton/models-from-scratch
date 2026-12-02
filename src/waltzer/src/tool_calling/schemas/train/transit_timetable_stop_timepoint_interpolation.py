"""Read published stop rows without turning estimates into scheduled times."""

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


EQUAL_STOPS = "equal time per stop interval; round down to whole minutes"
FORBIDDEN = "blank estimates forbidden"
UNDOCUMENTED = "not documented"


def _clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _render(row, method):
    _, _, value, _, _, start, end, offset, span = row
    if value is not None:
        return f"published {_clock(value)}"
    if method != EQUAL_STOPS or end is None:
        return "blank"
    return f"estimate {_clock(start + (end - start) * offset // span)}"


def _catalog():
    rng = Random(87125)
    stops = (
        "Alder",
        "Market",
        "West Pier",
        "Clay",
        "Museum",
        "Depot",
        "Farm",
        "Bay",
        "Park",
    )
    trips, legends, sheets = {}, {}, {}
    refs = (rng.sample(range(1000, 9999), 768) for _ in range(3))
    starts = rng.sample(range(350, 1280), 768)
    for trip, legend, sheet, start in zip(*refs, starts, strict=True):
        trip, legend, sheet = f"T{trip}", f"L{legend}", f"F{sheet}"
        left, stop, right = rng.sample(stops, 3)
        interval = rng.randrange(8, 36)
        end = start + interval if rng.randrange(5) else None
        span = rng.randrange(2, 7)
        offset = rng.randrange(1, span)
        value = start + rng.randrange(1, interval) if rng.randrange(3) == 0 else None
        row = (legend, stop, value, left, right, start, end, offset, span)
        method = rng.choice((EQUAL_STOPS, FORBIDDEN, UNDOCUMENTED))
        trips[trip] = row
        legends[legend] = (method, f"{left} {_clock(start)} toward {right}")
        # The archived rider sheet can reflect a correction not present in the source extract.
        archive = _render(row, method)
        if rng.randrange(4) == 0:
            archive = rng.choice(
                (
                    "blank",
                    f"published {_clock(start + 3)}",
                    f"estimate {_clock(start + 5)}",
                )
            )
        sheets[sheet] = (trip, stop, archive)
    return trips, legends, sheets


TRIPS, LEGENDS, SHEETS = _catalog()


def _row(trip, stop):
    legend, target, value, left, right, start, end, offset, span = TRIPS[trip]
    if stop != target:
        return {"cell": "stop not indexed"}
    return {
        "cell": "blank" if value is None else _clock(value),
        "legend": legend,
        "bounds": f"{left} {_clock(start)} to {right} {_clock(end) if end is not None else 'blank'}",
        "position": f"{offset} of {span} stop intervals",
    }


def _legend(legend):
    method, scope = LEGENDS[legend]
    return {"method": method, "scope": scope}


def _anchors(trip):
    _, _, _, left, right, start, end, _, _ = TRIPS[trip]
    return {
        "before": f"{left} {_clock(start)}",
        "after": f"{right} {_clock(end) if end is not None else 'blank'}",
    }


def _preview(trip, stop):
    row = TRIPS[trip]
    method, scope = LEGENDS[row[0]]
    return {
        "display": _render(row, method) if stop == row[1] else "stop not indexed",
        "segment": scope,
    }


def _sheet(sheet):
    trip, stop, display = SHEETS[sheet]
    return {"trip": trip, "stop": stop, "display": display}


def _cases(rng, count):
    for sheet in rng.sample(tuple(SHEETS), count):
        trip, stop, archive = SHEETS[sheet]
        row = TRIPS[trip]
        legend, _, value, left, right, start, end, offset, span = row
        method, _ = LEGENDS[legend]
        display = _render(row, method)
        if value is not None:
            finding = f"{stop} is explicitly published at {_clock(value)}; no interpolation is needed."
        elif method != EQUAL_STOPS:
            why = (
                "the legend prohibits estimates"
                if method == FORBIDDEN
                else "no interpolation convention is documented"
            )
            finding = f"Keep {stop} blank: {why}."
        elif end is None:
            finding = (
                f"Keep {stop} blank: the later bounding time at {right} is missing."
            )
        else:
            finding = (
                f"{stop}: {display}, not a published time. {left} {_clock(start)} to {right} {_clock(end)}, "
                f"{offset}/{span} of the interval; equal time per stop interval, rounded down to a minute."
            )
        check = (
            "The archive and source preview agree."
            if archive == display
            else "The archive and source preview disagree; do not treat either as corroborated by the other."
        )
        yield {
            "trip": trip,
            "stop": stop,
            "legend": legend,
            "sheet": sheet,
            "finding": finding,
            "check": check,
        }


TRIP = Parameter(("trip", "trip_ref"))
STOP = Parameter(("stop", "stop_name"))
LEGEND = Parameter(("legend", "key_ref"))
SHEET = Parameter(("sheet", "sheet_ref"))
SCHEMA = Schema(
    "transit_timetable_stop_timepoint_interpolation",
    (
        Tool(
            "row",
            ("read_stop_row", "get_stop_cell"),
            (
                "Read the source cell, bounds and legend reference.",
                "Inspect a published trip row for a stop.",
            ),
            (TRIP, STOP),
        ),
        Tool(
            "legend",
            ("read_timepoint_legend", "get_blank_rule"),
            (
                "Read the published blank-cell convention.",
                "Look up the interpolation rule by legend reference.",
            ),
            (LEGEND,),
        ),
        Tool(
            "anchors",
            ("read_timepoint_bounds", "get_flanking_rows"),
            (
                "Read the two flanking timepoint cells.",
                "Show the surrounding published timepoint rows.",
            ),
            (TRIP,),
        ),
        Tool(
            "preview",
            ("preview_rider_cell", "render_stop_preview"),
            (
                "Preview the source-based rider cell; makes no changes.",
                "Show what would display without publishing.",
            ),
            (TRIP, STOP),
        ),
        Tool(
            "sheet",
            ("read_rider_archive", "get_printed_cell"),
            (
                "Read a cell from the independently archived rider sheet.",
                "Look up the cell actually distributed on a sheet.",
            ),
            (SHEET,),
        ),
    ),
    (
        Task(
            "interpret_cell",
            (
                (
                    User(
                        (
                            "For {trip} at {stop}, is there a published time or a permitted estimate?",
                            "Can I quote a time from {trip} for {stop}? Separate estimates from printed times.",
                            "Determine what time, if any, the published data supports at {stop} on {trip}.",
                        )
                    ),
                    Call("row", trip="{trip}", stop="{stop}", save_as="cell"),
                    Call("legend", legend="{cell.legend}"),
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_convention",
            (
                (
                    User(
                        (
                            "What does timepoint legend {legend} say to do with blanks?",
                            "Read {legend} for me; I only need its interpolation convention.",
                            "Look up the published blank-cell rule in {legend}.",
                        )
                    ),
                    Call("legend", legend="{legend}"),
                    Assistant(("{result.scope}: {result.method}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "find_bounds",
            (
                (
                    User(
                        (
                            "Which published timepoint cells bracket the intermediate stop on {trip}?",
                            "Read the two flanking timepoints for {trip}; don't estimate a time.",
                            "On {trip} I just need the named bounds and their printed times.",
                        )
                    ),
                    Call("anchors", trip="{trip}"),
                    Assistant(("Before: {result.before}; after: {result.after}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_cell",
            (
                (
                    User(
                        (
                            "Preview the rider display for {trip} at {stop}; don't publish anything.",
                            "What would the source-based rider cell show at {stop} on {trip}? Preview only.",
                            "Give me a read-only rendering of the {trip} cell for {stop}.",
                        )
                    ),
                    Call("preview", trip="{trip}", stop="{stop}"),
                    Assistant(("Preview only ({result.segment}): {result.display}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_sheet",
            (
                (
                    User(
                        (
                            "Does archived sheet {sheet} agree with a fresh preview of its indexed cell?",
                            "Check the actual rider cell on {sheet} against the source-based preview.",
                            "Compare the archived display on {sheet} with what the source would show now.",
                        )
                    ),
                    Call("sheet", sheet="{sheet}", save_as="archive"),
                    Call("preview", trip="{archive.trip}", stop="{archive.stop}"),
                    Assistant(
                        (
                            "Archive: {archive.display}; preview: {result.display}. {check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "row": (direct_case, _row),
    "legend": (direct_case, _legend),
    "anchors": (direct_case, _anchors),
    "preview": (direct_case, _preview),
    "sheet": (direct_case, _sheet),
}
