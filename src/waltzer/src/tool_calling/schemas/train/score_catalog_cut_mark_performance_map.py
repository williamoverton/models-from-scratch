"""Map confirmed inclusive pencil cuts without altering the printed score."""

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


def _observe_bracket(rng, mark):
    reading = rng.choice(("match", "conflict", "unreadable"))
    if reading == "match":
        return mark
    start, end = mark
    delta = rng.choice((-1, 1)) if reading == "conflict" else None
    if rng.choice((False, True)):
        return (start + delta if delta is not None else None), end
    return start, (end + delta if delta is not None else None)


def _fixtures():
    rng = Random(80421)
    copies, inspections = {}, {}
    for copy, ticket in zip(
        rng.sample(range(1000, 9999), 768),
        rng.sample(range(1000, 9999), 768),
        strict=True,
    ):
        movement = rng.choice(("I", "II", "III", "IV"))
        start = rng.choice((1, rng.randint(20, 75)))
        end = start + rng.randint(30, 58)
        left = start + rng.randint(3, 10)
        right = left + rng.randint(4, 7)
        first = left, right
        shape = rng.choice(("overlap", "nested", "adjacent", "separate"))
        second_left = (
            left + 1
            if shape == "nested"
            else right - 2
            if shape == "overlap"
            else right + 1
            if shape == "adjacent"
            else right + 4
        )
        second_right = (
            right - 1 if shape == "nested" else second_left + rng.randint(3, 6)
        )
        second = second_left, second_right
        mark_id = f"J{ticket}"
        inspections[mark_id] = tuple(
            _observe_bracket(rng, mark) for mark in (first, second)
        )
        note = rng.choice(
            (
                "shorten the close if needed",
                "try the old concert cut",
                "pencil cuts to discuss",
            )
        )
        copies[f"C{copy}"] = movement, start, end, (first, second), mark_id, note
    return copies, inspections


COPIES, INSPECTIONS = _fixtures()


def _copy_movement(copy, movement):
    record = COPIES[copy]
    return record if record[0] == movement else None


def _span(interval):
    start, stop = interval
    return f"{start if start is not None else '?'}–{stop if stop is not None else '?'}"


def _marks(intervals):
    return "; ".join(
        f"{name} {_span(interval)}"
        for name, interval in zip(("A", "B"), intervals, strict=True)
    )


def _pencil(copy, movement):
    record = _copy_movement(copy, movement)
    return (
        {"pencil skip numbers": _marks(record[3]), "bracket scan": record[4]}
        if record
        else {"status": "not indexed"}
    )


def _anchors(inspection):
    return {"numbered bars at pencil brackets": _marks(INSPECTIONS[inspection])}


def _bounds(copy, movement):
    record = _copy_movement(copy, movement)
    return {"printed span": _span(record[1:3])} if record else {"status": "not indexed"}


def _rehearsal(copy, movement):
    record = _copy_movement(copy, movement)
    return {"rehearsal note": record[5]} if record else {"status": "not indexed"}


def _repeats(copy, movement):
    record = _copy_movement(copy, movement)
    if record is None:
        return {"status": "not indexed"}
    start, end = record[1:3]
    repeats = (
        f"Printed repeat {_span((start, start + 7))}"
        if (end - start) % 2
        else "No printed repeat"
    )
    return {"ink repeats": repeats}


def _merge(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(merged[-1][1], hi)
        else:
            merged.append((lo, hi))
    return merged


def _cases(rng, count):
    for copy in rng.sample(tuple(COPIES), count):
        movement, start, end, pencil, inspection, _ = COPIES[copy]
        anchors = INSPECTIONS[inspection]
        confirmed, issues = [], []
        for name, mark, staff in zip(("A", "B"), pencil, anchors, strict=True):
            if None in staff:
                endpoint = "start" if staff[0] is None else "end"
                issues.append(f"{name}'s {endpoint} is unresolved.")
            elif mark != staff:
                issues.append(
                    f"{name} conflicts: pencil {_span(mark)}, bracket {_span(staff)}."
                )
            elif start <= mark[0] <= mark[1] <= end:
                confirmed.append(mark)
        cuts = _merge(confirmed)
        kept = []
        cursor = start
        for lo, hi in cuts:
            if cursor < lo:
                kept.append((cursor, lo - 1))
            cursor = hi + 1
        if cursor <= end:
            kept.append((cursor, end))
        yield {
            "copy": copy,
            "movement": movement,
            "inspection": inspection,
            "cuts": ", ".join(map(_span, cuts)) or "none",
            "kept": ", ".join(map(_span, kept)),
            "status": " ".join((*issues, "Map is provisional."))
            if issues
            else "Both marks verified.",
        }


def _task(task_id, prompts, steps, reply):
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


COPY = Parameter(("copy", "score_copy"))
MOVEMENT = Parameter(("movement", "section"))
INSPECTION = Parameter(("inspection", "bracket_scan"))
SCHEMA = Schema(
    "score_catalog_cut_mark_performance_map",
    (
        Tool(
            "pencil",
            ("penciled_skip_numbers", "read_cut_annotations"),
            (
                "Read penciled skip spans and the independent bracket check reference.",
                "Transcribe penciled ranges for a specific copy and movement.",
            ),
            (COPY, MOVEMENT),
        ),
        Tool(
            "anchors",
            ("staff_bars_under_brackets", "read_cut_anchors"),
            (
                "Read numbered bars at the visible ends of the cut brackets.",
                "Independently identify the first and last marked bars from a bracket scan.",
            ),
            (INSPECTION,),
        ),
        Tool(
            "bounds",
            ("movement_printed_span", "numbered_movement_extent"),
            (
                "Read first and last printed bars of the movement.",
                "Get the numbered extent for this copy and movement.",
            ),
            (COPY, MOVEMENT),
        ),
        Tool(
            "rehearsal",
            ("rehearsal_pencil_note", "read_runthrough_comment"),
            (
                "Read the movement's historical rehearsal comment.",
                "Find informal run-through notes for a copy and movement.",
            ),
            (COPY, MOVEMENT),
        ),
        Tool(
            "repeats",
            ("ink_repeat_signs", "printed_repeats"),
            (
                "Read printed repeat signs rather than later pencil cuts.",
                "List ink repeats in the specified copy and movement.",
            ),
            (COPY, MOVEMENT),
        ),
    ),
    (
        _task(
            "inclusive_map",
            (
                "For {copy} movement {movement}, map the inclusive pencil skips and remaining bars in score order, ignoring repeats. Verify the bracket endpoints; leave uncertain cuts provisional.",
                "Which bars remain if we honor only verified pencil cuts in {copy}, {movement}? Compare penciled numbers with bracket placement, and give inclusive ranges in print order.",
                "Make a read-only cut map for {copy} movement {movement}. Reconcile annotations and actual brackets against the printed extent; don't expand repeats.",
            ),
            (
                Call(
                    "pencil", copy="{copy}", movement="{movement}", save_as="annotation"
                ),
                Call(
                    "anchors",
                    inspection="{annotation.bracket scan}",
                    save_as="physical",
                ),
                Call("bounds", copy="{copy}", movement="{movement}", save_as="extent"),
            ),
            "Confirmed skips: {cuts}. Kept in print order after confirmed cuts only: {kept}. {status}",
        ),
        _task(
            "pencil_only",
            (
                "What skip numbers did someone pencil into {copy}, movement {movement}? Don't resolve them yet.",
                "Transcribe the two handwritten cut spans in {copy} {movement} without treating them as verified.",
                "I want the literal pencil-number readings for {copy} movement {movement}, not a play-through.",
            ),
            (Call("pencil", copy="{copy}", movement="{movement}"),),
            "Pencil reads {result.pencil skip numbers}; not checked against the brackets.",
        ),
        _task(
            "anchors_only",
            (
                "Which numbered bars do the actual brackets touch on inspection {inspection}?",
                "Pull the staff endpoints from bracket reading {inspection}; report anything illegible.",
                "Look at {inspection}: I need the bar numbers under the brackets, not the penciled numerals.",
            ),
            (Call("anchors", inspection="{inspection}"),),
            "Physical bracket endpoints: {result.numbered bars at pencil brackets}.",
        ),
        _task(
            "print_extent",
            (
                "Give me the complete printed measure span for {copy} movement {movement}, before any handwritten cuts.",
                "Where does the original numbering begin and end in {copy}, movement {movement}?",
                "What first and last measure numbers bound {movement} in {copy}? Ignore pencil marks.",
            ),
            (Call("bounds", copy="{copy}", movement="{movement}"),),
            "Printed measure span: {result.printed span}, inclusive.",
        ),
        _task(
            "repeat_signs",
            (
                "Does {copy} movement {movement} have any printed repeat signs? Ignore pencil marks.",
                "List the ink repeats in {copy}, movement {movement}; I'm not asking about cuts.",
                "For {movement} in {copy}, where did the printer actually put repeats?",
            ),
            (Call("repeats", copy="{copy}", movement="{movement}"),),
            "{result.ink repeats}.",
        ),
        _task(
            "unapproved_rehearsal_note",
            (
                "Read the rehearsal comment for {copy} movement {movement}. Only mark a cut official if that note gives exact endpoints and approval.",
                "Check the old rehearsal note on {copy}, movement {movement}. Can that alone authorize a permanent cut?",
                "Pull the run-through annotation for {copy} {movement}; don't adopt it without an approved and identifiable range.",
            ),
            (Call("rehearsal", copy="{copy}", movement="{movement}"),),
            "The note says ‘{result.rehearsal note}’. It has neither exact endpoints nor approval. No cut adopted.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pencil": (direct_case, _pencil),
    "anchors": (direct_case, _anchors),
    "bounds": (direct_case, _bounds),
    "rehearsal": (direct_case, _rehearsal),
    "repeats": (direct_case, _repeats),
}
