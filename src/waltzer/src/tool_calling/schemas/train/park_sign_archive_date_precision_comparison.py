"""Compare inclusive civil date spans without strengthening archival date precision."""

from calendar import monthrange
from datetime import date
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


def _span(text):
    parts = [int(part) for part in text.split("-")]
    year = parts[0]
    if len(parts) == 1:
        return date(year, 1, 1), date(year, 12, 31)
    month = parts[1]
    if len(parts) == 2:
        return date(year, month, 1), date(year, month, monthrange(year, month)[1])
    day = date(year, month, parts[2])
    return day, day


def _bounds(text):
    lo, hi = _span(text)
    return f"{lo} through {hi}"


def _expand(text):
    precision = ("year", "month", "day")[text.count("-")]
    return {"precision": precision, "bounds": _bounds(text)}


def _compare(left, right):
    a, b = _span(left)
    c, d = _span(right)
    detail = ""
    if (a, b) == (c, d):
        relation = "equal spans"
    elif b < c:
        relation = "left strictly earlier"
        if (c - b).days == 1:
            detail = "; consecutive days, no overlap"
    elif d < a:
        relation = "right strictly earlier"
        if (a - d).days == 1:
            detail = "; consecutive days, no overlap"
    elif min(b, d) == max(a, c):
        relation = "share exactly one day"
        detail = f": {max(a, c)}"
    elif a <= c and d <= b:
        relation = "left contains right"
    elif c <= a and b <= d:
        relation = "right contains left"
    return {"relation": relation, "description": relation + detail}


def _fixtures():
    rng = Random(308171)
    refs = rng.sample(range(10000, 100000), 280)
    for number in refs:
        year = rng.randrange(1940, 2025)
        kind = rng.randrange(8)
        if kind == 0:
            left, right = str(year), str(year + rng.randrange(1, 5))
        elif kind == 1:
            left, right = str(year), f"{year}-01-01"
        elif kind == 2:
            left, right = str(year), f"{year}-12-31"
        elif kind == 3:
            left, right = str(year), f"{year}-{rng.randint(2, 11):02}"
        elif kind == 4:
            left = right = rng.choice(
                (str(year), f"{year}-{rng.randint(1, 12):02}", f"{year}-11-09")
            )
        elif kind == 5:
            leap = rng.randrange(1940, 2025, 4)
            left, right = f"{leap}-02", f"{leap}-02-29"
        elif kind == 6:
            left, right = f"{year}-02", f"{year}-03-01"
        else:
            left, right = f"{year}-06", f"{year}-07"
        if rng.randrange(2):
            left, right = right, left
        # The hand index has its own transcription, subject to swapped columns and lost precision.
        indexed = rng.choice(
            (
                (left, right),
                (left, right),
                (left, right),
                (right, left),
                (_span(left)[0].isoformat(), _span(right)[0].isoformat()),
            )
        )
        yield f"PS-{number}", (left, right, indexed)


_PAIRS = dict(_fixtures())


def _transcriptions(pair):
    left, right, _ = _PAIRS[pair]
    return {"left": left, "right": right}


def _index(pair):
    left, right = _PAIRS[pair][2]
    return {"hand_index": _compare(left, right)["relation"]}


def _audit(pair, left, right):
    observed_left, observed_right, (index_left, index_right) = _PAIRS[pair]
    if (left, right) != (observed_left, observed_right):
        return {
            "note": "The supplied text is not the paired transcription; no verification."
        }
    civil = _compare(left, right)
    indexed = _compare(index_left, index_right)["relation"]
    agreement = "agrees" if indexed == civil["relation"] else "disagrees"
    return {
        "note": f"Civil spans: {civil['description']}. The hand index {agreement} ({indexed})."
    }


def _cases(rng, count):
    for pair in rng.sample(tuple(_PAIRS), count):
        left, right, _ = _PAIRS[pair]
        yield {"pair": pair, "left": left, "right": right}


_PAIR = Parameter(("pair", "pair_ref"))
_LEFT = Parameter(("left", "first_text"))
_RIGHT = Parameter(("right", "second_text"))
_READ = Call("read", pair="{pair}", save_as="dates")


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


SCHEMA = Schema(
    "park_sign_archive_date_precision_comparison",
    (
        Tool(
            "read",
            ("read_sign_dates", "paired_card_text"),
            (
                "Read original left and right date strings.",
                "Retrieve verbatim paired date transcriptions.",
            ),
            (_PAIR,),
        ),
        Tool(
            "index",
            ("read_date_index", "indexed_order_note"),
            (
                "Read a hand-indexed date relation.",
                "Fetch the relation entered by the indexer.",
            ),
            (_PAIR,),
        ),
        Tool(
            "expand",
            ("civil_date_span", "inclusive_date_bounds"),
            (
                "Bound one civil date string at its recorded precision.",
                "Expand year, month or day to inclusive limits.",
            ),
            (Parameter(("text", "civil_date")),),
        ),
        Tool(
            "compare",
            ("compare_civil_dates", "relate_date_spans"),
            (
                "Compare two inclusive civil date spans.",
                "Find the calendar relation of two date strings.",
            ),
            (_LEFT, _RIGHT),
        ),
        Tool(
            "audit",
            ("verify_index_relation", "crosscheck_date_index"),
            (
                "Check paired transcriptions against the separate hand index.",
                "Compare civil ordering with an independently keyed index.",
            ),
            (_PAIR, _LEFT, _RIGHT),
        ),
    ),
    (
        _task(
            "verbatim",
            (
                "Copy both dates as written for {pair}; don't supply missing months or days.",
                "What date text is actually on the two cards for {pair}? No normalization.",
                "Read the raw left and right dates on {pair}. Leave their precision alone.",
            ),
            _READ,
            Assistant(("Left: {dates.left}; right: {dates.right}, as transcribed.",)),
        ),
        _task(
            "index_only",
            (
                "What did the hand index say about the order for {pair}?",
                "Pull the clerk's comparison for {pair}, without checking the calendar yet.",
                "For {pair}, quote only the date relation already in the handwritten index.",
            ),
            Call("index", pair="{pair}"),
            Assistant(("The hand index says: {result.hand_index}.",)),
        ),
        _task(
            "one_span",
            (
                "What are the inclusive civil bounds of {left}? Keep its recorded precision.",
                "Expand {left} to its earliest and latest possible days, not a corrected date.",
                "How much of the calendar does the recorded date {left} cover?",
            ),
            Call("expand", text="{left}"),
            Assistant(
                (
                    "{left} has {result.precision} precision: {result.bounds}, inclusive.",
                )
            ),
        ),
        _task(
            "calendar_relation",
            (
                "Compare left {left} and right {right} as inclusive civil date ranges.",
                "Is the span for {left} earlier, later or shared with {right}? Keep that left-right order.",
                "Give the civil range relation for {left} (left) vs {right} (right), not guessed exact days.",
            ),
            Call("compare", left="{left}", right="{right}"),
            Assistant(("{left} vs {right}: {result.description}.",)),
        ),
        _task(
            "audit_without_edit",
            (
                "Check {pair}'s hand index against the written dates. I haven't approved changes.",
                "Does the clerk's order agree with the original date spans for {pair}? Report only.",
                "Before anyone corrects {pair}, cross-check the hand index using the two transcriptions.",
            ),
            _READ,
            Call("audit", pair="{pair}", left="{dates.left}", right="{dates.right}"),
            Assistant(("{dates.left} vs {dates.right}. {result.note} No edit made.",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("read", _transcriptions),
        ("index", _index),
        ("expand", _expand),
        ("compare", _compare),
        ("audit", _audit),
    )
}
