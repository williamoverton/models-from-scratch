"""Count departures on a published grid only when phase and boundaries are known."""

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


def _clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _departures(start, end, headway, rule):
    mode, phase, left, right = rule
    if mode != "exact grid" or phase is None or "unspecified" in (left, right):
        return None
    first_allowed = start + (left == "exclusive")
    first = first_allowed + (phase - first_allowed) % headway
    return range(first, end + (right == "inclusive"), headway)


def _catalog():
    rng = Random(80414)
    windows, rules, tallies = {}, {}, {}
    ids = (rng.sample(range(1000, 9999), 768) for _ in range(3))
    starts = rng.sample(range(330, 1200), 768)
    for window, rule_ref, tally, start in zip(*ids, starts, strict=True):
        window, rule_ref, tally = f"W{window}", f"N{rule_ref}", f"A{tally}"
        headway = rng.randrange(4, 23)
        end = start + rng.choice(
            (headway * rng.randrange(1, 9), rng.randrange(2, headway * 8))
        )
        mode = rng.choice(("exact grid", "exact grid", "exact grid", "headway only"))
        phase = (
            None
            if mode == "headway only"
            else rng.choice(
                (start, start, end, start - rng.randrange(1, headway), None)
            )
        )
        left, right = rng.choices(
            ("inclusive", "exclusive", "unspecified"), weights=(9, 9, 2), k=2
        )
        rule = (mode, phase, left, right)
        windows[window] = (start, end, headway, rule_ref)
        rules[rule_ref] = (window, rule)
        grid = _departures(start, end, headway, rule)
        # A separately archived departure-list tally can omit or add an item, even for an exact grid.
        base = (end - start) // headway if grid is None else len(grid)
        count = max(0, base + rng.choice((-1, 0, 0, 0, 0, 1)))
        tallies[tally] = (window, str(count) if rng.randrange(12) else "unreadable")
    return windows, rules, tallies


WINDOWS, RULES, TALLIES = _catalog()


def _window(window):
    start, end, headway, ref = WINDOWS[window]
    return {
        "start": _clock(start),
        "end": _clock(end),
        "headway_min": headway,
        "rule": ref,
    }


def _grid_rule(rule):
    window, (mode, phase, left, right) = RULES[rule]
    start, end, _, _ = WINDOWS[window]
    return {
        "mode": mode,
        "phase": "not published" if phase is None else _clock(phase),
        "start": f"{_clock(start)} {left}",
        "end": f"{_clock(end)} {right}",
    }


def _markers(window):
    start, end, _, ref = WINDOWS[window]
    _, (_, _, left, right) = RULES[ref]
    return {"start": f"{_clock(start)} {left}", "end": f"{_clock(end)} {right}"}


def _preview(window):
    start, end, headway, ref = WINDOWS[window]
    grid = _departures(start, end, headway, RULES[ref][1])
    return {
        "count": "not supported" if grid is None else str(len(grid)),
        "window_time": f"{_clock(start)}–{_clock(end)}",
    }


def _archive(tally):
    window, count = TALLIES[tally]
    return {"window": window, "count": count}


def _cases(rng, count):
    for tally in rng.sample(tuple(TALLIES), count):
        window, archived_count = TALLIES[tally]
        start, end, headway, ref = WINDOWS[window]
        _, rule = RULES[ref]
        mode, phase, left, right = rule
        grid = _departures(start, end, headway, rule)
        if grid is not None:
            times = ", ".join(map(_clock, grid)) if grid else "none"
            answer = (
                f"{len(grid)} departures: {times}. Phase {_clock(phase)}, every {headway} min; "
                f"{_clock(start)} {left}, {_clock(end)} {right}."
            )
        elif mode == "headway only":
            answer = f"Every {headway} min is a headway, not an exact count or list of departures."
        else:
            missing = []
            if phase is None:
                missing.append("phase")
            if left == "unspecified":
                missing.append("start marker")
            if right == "unspecified":
                missing.append("end marker")
            answer = f"No supported exact departures: missing {', '.join(missing)}."
        if grid is None or archived_count == "unreadable":
            check = "Can't confirm a count without two usable tallies."
        elif str(len(grid)) == archived_count:
            check = "The independent tally agrees on the count, not necessarily the individual times."
        else:
            check = (
                "The counts differ; the archive does not confirm the calculated count."
            )
        yield {
            "window": window,
            "rule": ref,
            "tally": tally,
            "answer": answer,
            "check": check,
        }


WINDOW = Parameter(("window", "window_ref"))
RULE = Parameter(("rule", "schedule_note"))
TALLY = Parameter(("tally", "archive_ref"))
SCHEMA = Schema(
    "transit_timetable_frequency_window_endpoint",
    (
        Tool(
            "window",
            ("read_frequency_window", "get_window_row"),
            (
                "Read start, end, headway and linked schedule rule.",
                "Look up the published frequency window row.",
            ),
            (WINDOW,),
        ),
        Tool(
            "rule",
            ("read_departure_grid_rule", "get_frequency_note"),
            (
                "Read mode, repeating-grid phase and both boundary markers.",
                "Read the note; its phase anchors the grid, not the first trip.",
            ),
            (RULE,),
        ),
        Tool(
            "markers",
            ("read_boundary_markers", "get_endpoint_inclusion"),
            (
                "Read the window's endpoint times and inclusion flags only.",
                "Show the published start and end boundaries and how each is treated.",
            ),
            (WINDOW,),
        ),
        Tool(
            "preview",
            ("preview_departure_count", "render_window_count"),
            (
                "Show an exact count preview if supported; no timetable changes.",
                "Preview the computed count without publishing a departure list.",
            ),
            (WINDOW,),
        ),
        Tool(
            "archive",
            ("read_archive_tally", "get_list_count"),
            (
                "Read an independent archived departure-list tally and its window ref.",
                "Look up the retained count from an already published list.",
            ),
            (TALLY,),
        ),
    ),
    (
        Task(
            "resolve_departures",
            (
                (
                    User(
                        (
                            "How many exact departures are supported by {window}, and at what times?",
                            "Count and list departures for {window} only if the schedule pins them down.",
                            "For {window}, distinguish a documented departure grid from just a headway.",
                        )
                    ),
                    Call("window", window="{window}", save_as="row"),
                    Call("rule", rule="{row.rule}"),
                    Assistant(("{answer}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_rule",
            (
                (
                    User(
                        (
                            "Read {rule} for the published mode, phase and endpoint markers; no count.",
                            "Which phase and boundary rules does note {rule} specify? Is it exact or headway-only?",
                            "Quote the timing evidence in note {rule} without enumerating trips.",
                        )
                    ),
                    Call("rule", rule="{rule}"),
                    Assistant(
                        (
                            "{result.mode}; phase {result.phase}. Start {result.start}; end {result.end}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_boundaries",
            (
                (
                    User(
                        (
                            "What are the two boundary times and inclusion markers for {window}?",
                            "Read the endpoints for {window}. I need their exact times and whether each is included.",
                            "Just give me the start and end times with their published boundary flags on {window}.",
                        )
                    ),
                    Call("markers", window="{window}"),
                    Assistant(("Start {result.start}; end {result.end}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_count",
            (
                (
                    User(
                        (
                            "Preview the departure count for {window} without publishing anything.",
                            "Give me a read-only count preview for {window}; don't list the individual departures.",
                            "What count would the unsaved preview show for {window}?",
                        )
                    ),
                    Call("preview", window="{window}"),
                    Assistant(
                        ("{result.window_time}: exact count preview {result.count}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_tally",
            (
                (
                    User(
                        (
                            "Does the archive tally {tally} match the supported count for its window?",
                            "Check retained list count {tally} against a fresh count preview.",
                            "Compare independently archived tally {tally} with the count supported by the source window.",
                        )
                    ),
                    Call("archive", tally="{tally}", save_as="archive"),
                    Call("preview", window="{archive.window}"),
                    Assistant(
                        (
                            "Archive: {archive.count}; exact count preview: {result.count}. {check}",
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
    "window": (direct_case, _window),
    "rule": (direct_case, _grid_rule),
    "markers": (direct_case, _markers),
    "preview": (direct_case, _preview),
    "archive": (direct_case, _archive),
}
