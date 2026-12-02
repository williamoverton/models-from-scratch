"""Place fictional paper time marks on feasible dates using archival constraints."""

from datetime import date, timedelta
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


_ORDER = {
    "A": "A strictly before B",
    "B": "B strictly before A",
    "?": "No precedence legible",
}


def _clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _feasible(marks, end_day, start, end, order):
    ceiling = end_day * 1440 + end
    choices = [
        [
            (day, day * 1440 + minute)
            for day in range(end_day + 1)
            if start <= day * 1440 + minute <= ceiling
        ]
        for minute in marks
    ]
    return [
        (a_day, b_day)
        for (a_day, a_time), (b_day, b_time) in product(*choices)
        if order == "?"
        or (order == "A" and a_time < b_time)
        or (order == "B" and b_time < a_time)
    ]


def _fixtures():
    rng = Random(912414)
    sheets, cues, copies = {}, {}, {}
    seen_sheets, seen_cues, seen_copies = set(), set(), set()
    ids = iter(rng.sample(range(1100, 9999), 600))
    while len(sheets) < 200:
        first_day = date(1934, 1, 1) + timedelta(days=rng.randrange(360))
        late, early = rng.randrange(1380, 1439), rng.randrange(5, 59)
        shape = rng.randrange(6)
        if shape == 0:
            marks, span, lower, upper = (late, early), 1, late - 4, early + 7
        elif shape == 1:
            marks, span, lower, upper = (late, early), 2, late - 4, early + 7
        elif shape == 2:
            marks, span, lower, upper = (late, early), 0, early - 4, late + 1
        elif shape == 3:
            marks, span, lower, upper = (late, early), 1, early, late
        elif shape == 4:
            marks, span, lower, upper = (early, early + 48), 0, early - 5, early + 48
        else:
            marks, span, lower, upper = (late, late), 1, late, late
        if shape == 1:
            late_day = rng.randrange(2)
            original_days = late_day, late_day + 1
        elif shape == 3:
            original_days = rng.randrange(2), rng.randrange(2)
        elif shape == 4:
            original_days = 0, 0
        else:
            original_days = 0, 1
        if rng.randrange(2):
            marks, order = marks[::-1], "B"
            original_days = original_days[::-1]
        else:
            order = "A"
        if shape == 3:
            order = "?"
        # The separate dated copy does not use the bookends or solve the constraints.
        observed = original_days[0] + rng.choice((0, 0, 0, -1, 2))
        bookended_marks = first_day, marks, span, lower, upper
        order_slip = order, marks
        dated_line = (first_day + timedelta(days=observed)).isoformat(), marks[0]
        if (
            bookended_marks in seen_sheets
            or order_slip in seen_cues
            or dated_line in seen_copies
        ):
            continue
        seen_sheets.add(bookended_marks)
        seen_cues.add(order_slip)
        seen_copies.add(dated_line)
        sheet, cue, copy = (f"{prefix}{next(ids)}" for prefix in ("F", "Q", "R"))
        sheets[sheet] = *bookended_marks, rng.choice(("A", "B")), cue, copy
        cues[cue] = order_slip
        copies[copy] = dated_line
    return sheets, cues, copies


SHEETS, CUES, COPIES = _fixtures()


def _cases(rng, count):
    for sheet in rng.sample(tuple(SHEETS), count):
        *_, cue, copy = SHEETS[sheet]
        yield {"sheet": sheet, "cue": cue, "copy": copy}


def _sheet(sheet):
    day, (a, b), span, lower, upper, first, cue, copy = SHEETS[sheet]
    rows = (
        f"A {_clock(a)}; B {_clock(b)}"
        if first == "A"
        else f"B {_clock(b)}; A {_clock(a)}"
    )
    return {
        "marks": rows,
        "bookends": f"{day} {_clock(lower)} to {day + timedelta(days=span)} {_clock(upper)} inclusive",
        "cue": cue,
        "copy": copy,
    }


def _cue(cue):
    order, (a, b) = CUES[cue]
    return {"order": _ORDER[order], "anchors": f"A {_clock(a)}; B {_clock(b)}"}


def _solve(sheet, cue):
    day, marks, span, lower, upper, _, linked_cue, _ = SHEETS[sheet]
    if cue != linked_cue:
        return {"finding": "The precedence slip is not linked to this sheet."}
    order, _ = CUES[cue]
    matches = _feasible(marks, span, lower, upper, order)
    days = [(day + timedelta(days=i)).isoformat() for i in range(span + 1)]
    possible_a = ",".join(days[i] for i in sorted({a for a, _ in matches})) or "none"
    if not matches:
        finding = "Impossible under the bookends and order cue."
    elif len(matches) == 1:
        a, b = matches[0]
        finding = f"Unique: A {days[a]}, B {days[b]}."
    else:
        offsets = " ".join(f"({a},{b})" for a, b in matches)
        finding = f"Tie: {offsets} (A,B day offsets from {day})."
    return {"a_dates": possible_a, "finding": finding}


def _compare(copy, a_dates):
    observed, _ = COPIES[copy]
    relation = "A fits." if observed in a_dates.split(",") else "A conflicts."
    return {"date": observed, "relation": relation}


def _copy(copy):
    observed, mark = COPIES[copy]
    return {"date": observed, "mark": _clock(mark)}


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    id="kiln_log_midnight_sequence_constraints",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("read_sequence_sheet", "open_date_bookends"),
            (
                "Read scan-order marks and dated bookends.",
                "Get paper marks, date limits, and slip IDs.",
            ),
            (Parameter(("sheet", "folio")),),
        ),
        Tool(
            "cue",
            ("read_precedence_slip", "lookup_order_cue"),
            ("Read the separate order slip.", "Report any recorded precedence."),
            (Parameter(("cue", "order_ref")),),
        ),
        Tool(
            "solve",
            ("solve_row_dates", "enumerate_date_placements"),
            (
                "Solve dates using a sheet and order slip.",
                "Apply dated bookends and precedence.",
            ),
            (Parameter(("sheet", "folio")), Parameter(("cue", "order_ref"))),
        ),
        Tool(
            "copy",
            ("read_dated_copy", "open_duplicate_date"),
            (
                "Read row A's independent copy date.",
                "Get the separately recorded date for A.",
            ),
            (Parameter(("copy", "copy_ref")),),
        ),
        Tool(
            "compare",
            ("compare_row_a_date", "check_duplicate_placement"),
            (
                "Check copy against allowed A dates (ISO CSV or 'none').",
                "Compare A's independent date with ISO dates or 'none'.",
            ),
            (Parameter(("copy", "copy_ref")), Parameter(("a_dates", "allowed_dates"))),
        ),
    ),
    tasks=(
        _task(
            "derive_dates",
            (
                "Place both rows on dates for {sheet} using precedence slip {cue}. Keep all feasible placements.",
                "With {sheet} and {cue}, is there one dating, a tie, or no solution? Give the possible pairs.",
                "Which dates could these marks belong to? Apply slip {cue} and the bookends on {sheet}.",
            ),
            Call("solve", sheet="{sheet}", cue="{cue}"),
            reply="{result.finding}",
        ),
        _task(
            "audit_copy",
            (
                "For {sheet}, place both rows and check if its independent copy date for A fits.",
                "Solve {sheet} with its linked order slip; compare row A against the dated copy.",
                "Audit {sheet}: show feasible pairs, then check the independent date for A.",
            ),
            Call("sheet", save_as="source", sheet="{sheet}"),
            Call("solve", save_as="solution", sheet="{sheet}", cue="{source.cue}"),
            Call("compare", copy="{source.copy}", a_dates="{solution.a_dates}"),
            reply="{solution.finding} Copy A: {result.date}. {result.relation}",
        ),
        _task(
            "precedence_only",
            (
                "What marks and order, if any, are written on slip {cue}? Don't assign dates.",
                "Read {cue}'s arrow cue and the two marks it refers to.",
                "Give me {cue}'s anchor marks and tell me which row comes first, if legible.",
            ),
            Call("cue", cue="{cue}"),
            reply="{result.anchors}. {result.order}.",
        ),
        _task(
            "copy_only",
            (
                "Read row A's dated line from copy {copy}. No comparison yet.",
                "What date and time are written for A in independent duplicate {copy}?",
                "Transcribe A's dated mark in {copy}, without dating the original sheet.",
            ),
            Call("copy", copy="{copy}"),
            reply="Copy {copy}, row A: {result.date} {result.mark}.",
        ),
        _task(
            "hold_date_entry",
            (
                "Don't record a date yet. For {sheet}, give me the rows in scan order and the bookends.",
                "I'm not authorizing a catalog date change. Read the paper marks and dated limits on {sheet}.",
                "Before I decide whether to update {sheet}, show its rows as listed and the inclusive bookends only.",
            ),
            Call("sheet", sheet="{sheet}"),
            reply="{result.marks}. Bookends: {result.bookends}. No date entered.",
        ),
    ),
)

SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "cue": (direct_case, _cue),
    "solve": (direct_case, _solve),
    "copy": (direct_case, _copy),
    "compare": (direct_case, _compare),
}
