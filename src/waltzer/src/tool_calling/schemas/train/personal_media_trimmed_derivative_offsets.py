"""Map source cues to half-open derivative windows without editing files."""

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


def _records():
    rng = Random(72518)
    ids = iter(rng.sample(range(1000, 9999), 6000))
    for _ in range(1000):
        cue, source, other, a, b, c = (str(next(ids)) for _ in range(6))
        start = rng.randrange(10, 180)
        boundary = start + rng.randrange(5, 20)
        middle = rng.randrange(start + 1, boundary)
        end = boundary + rng.randrange(3, 12)
        second = rng.choice(
            (start - 1, start, middle, boundary - 1, boundary, boundary, end, None)
        )
        a_start = None if rng.random() < 0.2 else start
        windows = [
            (a, source, a_start, boundary),
            (b, source, middle, end),
            (c, other, start, end),
        ]
        rng.shuffle(windows)
        picked = rng.choice(windows)
        # The player index has its own source offset and may omit a cue entirely.
        playback_start = rng.choice((start, middle, picked[2], picked[2], None))
        playback = (
            second - playback_start
            if playback_start is not None
            and second is not None
            and second >= playback_start
            else None
        )
        yield cue, (source, second, windows, picked, playback, start, end)


_CUES = dict(_records())
_SOURCES = {row[0]: row[2] for row in _CUES.values()}
for source, _, windows, *_ in _CUES.values():
    for window in windows:
        owner = window[1]
        if owner != source:
            _SOURCES[owner] = [window]
_WINDOWS = {
    view: (source, start, end)
    for row in _CUES.values()
    for view, source, start, end in row[2]
}


def _cue(cue):
    source, second, *_ = _CUES[cue]
    return {"source": source, "original_second": second}


def _views(source):
    return {"nearby [view,source,start,end]": _SOURCES[source]}


def _bounds(view):
    source, start, end = _WINDOWS[view]
    return {"source": source, "start": start, "end": end}


def _playback(view, cue):
    row = _CUES[cue]
    return {"observed_offset": row[4] if row[3][0] == view else None}


def _relative(original, start, end):
    point, first, stop = int(original), int(start), int(end)
    if not first <= point < stop:
        return "Outside the half-open window; no relative offset."
    return f"Relative offset: {point - first} s."


def _view_status(source, second, view):
    _, owner, start, end = view
    if owner != source:
        return "different source"
    if second is None:
        return "original cue time missing"
    if second >= end:
        return "outside (at or beyond end)"
    if start is None:
        return "trim start missing"
    if second < start:
        return "outside (before start)"
    return f"{second - start} s"


def _cases(rng, count):
    for cue, row in rng.sample(tuple(_CUES.items()), count):
        source, second, windows, picked, observed, start, end = row
        summary = "; ".join(
            f"{view[0]}: {_view_status(source, second, view)}" for view in windows
        )
        roster = "; ".join(
            f"{view} from {owner}: [{first if first is not None else '?'},{stop})"
            for view, owner, first, stop in windows
        )
        picked_start = picked[2]
        expected = (
            max(0, second - picked_start)
            if second is not None and picked_start is not None
            else rng.choice((0, 3, 9))
        )
        verdict = (
            f"Player index agrees at {expected} s."
            if observed == expected
            else f"Player index says {observed} s, not {expected} s."
            if observed is not None
            else f"No indexed offset; {expected} s is unverified."
        )
        point = second if second is not None else rng.choice((start - 1, start, end))
        yield {
            "cue": cue,
            "view": picked[0],
            "source": source,
            "summary": summary,
            "roster": roster,
            "status": _view_status(source, second, picked),
            "expected": expected,
            "verdict": verdict,
            "point": point,
            "start": start,
            "end": end,
        }


_RULE = "Require exact source ID and start <= cue < end; subtract start for each match. Report missing evidence; do not edit files."
_CUE = Call("cue", cue="{cue}", save_as="marker")
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("cue", _cue),
        ("views", _views),
        ("bounds", _bounds),
        ("playback", _playback),
        ("relative", _relative),
    )
}


SCHEMA = Schema(
    id="personal_media_trimmed_derivative_offsets",
    offer_all_tools=True,
    tools=(
        Tool(
            "cue",
            ("read_original_cue", "inspect_source_marker"),
            (
                "Read a source marker's original time and source ID.",
                "Look up the cue in original timeline coordinates.",
            ),
            (Parameter(("cue", "marker_id")),),
        ),
        Tool(
            "views",
            ("find_trim_candidates", "list_derivative_windows"),
            (
                "Read candidate trim windows and their source provenance.",
                "List nearby derivative views, their owners and bounds.",
            ),
            (Parameter(("source", "original_id")),),
        ),
        Tool(
            "bounds",
            ("read_single_trim_bounds", "inspect_view_window"),
            (
                "Read one view's source ID and original start/end.",
                "Look up original-coordinate bounds for one named trim.",
            ),
            (Parameter(("view", "derivative_id")),),
        ),
        Tool(
            "playback",
            ("read_player_cue_index", "inspect_playback_offset"),
            (
                "Read an independently indexed offset for one view and cue.",
                "Check the player index, which may not have a cue offset.",
            ),
            (Parameter(("view", "derivative_id")), Parameter(("cue", "marker_id"))),
        ),
        Tool(
            "relative",
            ("calculate_trim_offset", "subtract_trim_start"),
            (
                "Convert supplied seconds within a half-open window, without editing.",
                "Calculate a relative timestamp using explicit start and exclusive end.",
            ),
            (
                Parameter(("original", "source_second")),
                Parameter(("start", "in_second")),
                Parameter(("end", "out_second")),
            ),
        ),
    ),
    tasks=(
        Task(
            "cue",
            (
                (
                    User(
                        (
                            "Read cue {cue} in original-media coordinates only.",
                            "What's the original source and source second for marker {cue}?",
                            "Show where cue {cue} came from, not where a player places it.",
                        )
                    ),
                    _CUE,
                    Assistant(
                        (
                            "Source {marker.source}; original second: {marker.original_second} (None means undocumented).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "views",
            (
                (
                    User(
                        (
                            "List nearby candidate views for source {source}; no cue lookup.",
                            "Find the derivative windows around {source}, including near matches.",
                            "Show the view roster for original {source}, including owners and bounds.",
                        )
                    ),
                    Call("views", source="{source}"),
                    Assistant(
                        (
                            "{roster}, in original seconds. A question mark means the start is unrecorded.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bounds",
            (
                (
                    User(
                        (
                            "Read view {view}'s source and trim boundaries by themselves.",
                            "What source and original-time window does trim {view} record?",
                            "Inspect just the window metadata for {view}.",
                        )
                    ),
                    Call("bounds", view="{view}"),
                    Assistant(
                        (
                            "Source {result.source}, start {result.start}, exclusive end {result.end}; None means undocumented.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "all_offsets",
            (
                (
                    User(
                        (
                            "Map cue {cue} across the nearby views. " + _RULE,
                            "Find every derivative offset for {cue}, including overlapping views. "
                            + _RULE,
                            "Which candidate trims can display marker {cue}, and at what offset? "
                            + _RULE,
                        )
                    ),
                    _CUE,
                    Call("views", source="{marker.source}", save_as="windows"),
                    Assistant(("{summary}. No files changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "single_offset",
            (
                (
                    User(
                        (
                            "Map cue {cue} to view {view} alone. " + _RULE,
                            "Can {view} display {cue}, and at what offset? Ignore all other views. "
                            + _RULE,
                            "Check only the {cue}–{view} mapping. " + _RULE,
                        )
                    ),
                    Call("bounds", view="{view}", save_as="bounds"),
                    _CUE,
                    Assistant(("View {view}: {status}. No files changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "arithmetic",
            (
                (
                    User(
                        (
                            "For window [{start}, {end}), convert source second {point} to a trim offset if it fits.",
                            "Just calculate: source cue {point} s, start {start} s, exclusive end {end} s.",
                            "In [{start}, {end}), where does source second {point} land relative to start?",
                        )
                    ),
                    Call("relative", original="{point}", start="{start}", end="{end}"),
                    Assistant(("{result}",)),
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
                            "My cue sheet says {expected} s for cue {cue} in view {view}. Verify against the separate player index.",
                            "Compare the indexed offset for {cue} in {view} with my expected {expected} seconds.",
                            "Does the player independently record {expected} s for {cue} in {view}?",
                        )
                    ),
                    Call("playback", view="{view}", cue="{cue}"),
                    Assistant(("{verdict}",)),
                ),
            ),
            _cases,
        ),
    ),
)
