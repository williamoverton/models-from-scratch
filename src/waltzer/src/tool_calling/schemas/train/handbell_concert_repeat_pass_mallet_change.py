"""Resolve mallet changes on traversals of the marked repeat, not on bar visits elsewhere."""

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

_GLYPHS = ("boxed M", "flagged M", "diamond M", "circled M")
_MALLETS = ("soft yarn", "medium rubber", "hard rubber", "felt")


def _records():
    rng = Random(46441)
    refs = iter(rng.sample(range(10000, 99999), 1800))
    rows = []
    for _ in range(300):
        mark, legend, repeat, take, edition, route = (str(next(refs)) for _ in range(6))
        first = rng.randint(8, 83)
        last = first + rng.randint(2, 7)
        change_bar = rng.randint(first, last)
        style = rng.choice(("returns", "traversals", "cropped"))
        passes = rng.randint(2, 5)
        if style == "returns":
            notation = f"First traversal plus {passes - 1} additional returns."
        elif style == "traversals":
            notation = f"Repeat instruction: {passes} total traversals."
        else:
            notation = "Backward repeat visible; count is cropped. At least two traversals are specified."
        ordinal = rng.choice((None, None, 1, 2, 3, 4, 5, 6))
        glyph = rng.choice(_GLYPHS)
        mallet = rng.choice(_MALLETS)
        if ordinal is None:
            rule = f"Switch to {mallet} on every traversal of this repeat."
            reading = (
                f"use {mallet} on every pass; the final pass number is not visible"
                if style == "cropped"
                else f"use {mallet} on passes 1–{passes}, all traversals"
            )
        else:
            rule = f"Switch to {mallet} only on traversal {ordinal}, counted from the first entry."
            if style == "cropped" and ordinal > 2:
                reading = f"the key calls for {mallet} on pass {ordinal} only, but the score does not confirm that pass exists"
            elif style != "cropped" and ordinal > passes:
                reading = f"the requested pass {ordinal} is outside the {passes} traversals; no mallet change is supported"
            else:
                reading = (
                    f"use {mallet} only on pass {ordinal}; no change on the others"
                )

        # The take log is an observation, not a copy of the engraved route count.
        observed = rng.choice((1, 1, 2, 3, 4, 5))
        complete = rng.random() < 0.72
        unit = "traversal" if observed == 1 else "traversals"
        take_read = f"{observed} {unit} {'in the complete take' if complete else 'before logging stopped'}"
        if style == "cropped":
            if complete and observed < 2:
                check = "the complete take has one traversal, below the printed minimum of two; it disagrees even though the exact count is cropped"
            elif not complete and observed < 2:
                check = "the partial log has only one traversal so far; it cannot establish whether the take met the printed minimum of two"
            else:
                check = f"the log shows {take_read}, meeting the printed minimum of two, but the exact score count is cropped"
        elif not complete:
            check = (
                f"the partial log already shows {observed} traversals, more than the printed {passes}"
                if observed > passes
                else f"the partial log shows {observed} so far; it cannot verify the printed {passes}"
            )
        elif observed == passes:
            check = f"the complete take and score agree on {passes} traversals"
        else:
            check = f"the complete take has {observed} traversals; the score calls for {passes}"
        rows.append(
            dict(
                mark=mark,
                legend=legend,
                repeat=repeat,
                take=take,
                edition=edition,
                route=route,
                glyph=glyph,
                first=first,
                last=last,
                change_bar=change_bar,
                notation=notation,
                rule=rule,
                reading=reading,
                take_read=take_read,
                check=check,
            )
        )
    return rows


_ROWS = _records()
_MARKS, _LEGENDS, _REPEATS, _TAKES, _ROUTES = (
    {row[key]: row for row in _ROWS}
    for key in ("mark", "legend", "repeat", "take", "route")
)


def _cases(rng, count):
    yield from rng.sample(_ROWS, count)


def _crop(mark):
    row = _MARKS[mark]
    return {
        key: row[key] for key in ("edition", "glyph", "change_bar", "legend", "repeat")
    }


def _legend(entry):
    row = _LEGENDS[entry]
    return {key: row[key] for key in ("edition", "glyph", "rule")}


def _structure(repeat):
    row = _REPEATS[repeat]
    return {
        "bars": f"{row['first']}-{row['last']}",
        "notation": row["notation"],
        "take": row["take"],
    }


def _take(take):
    return _TAKES[take]["take_read"]


def _route(route):
    row = _ROUTES[route]
    return {
        "edition": row["edition"],
        "bars": f"{row['first']}-{row['last']}",
        "repeat": row["repeat"],
        "mark": row["mark"],
    }


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


_CROP = Call("crop", mark="{mark}", save_as="print_view")
_STRUCTURE = Call("structure", repeat="{repeat}", save_as="repeat_view")
SCHEMA = Schema(
    "handbell_concert_repeat_pass_mallet_change",
    (
        Tool(
            "crop",
            ("read_mallet_mark", "inspect_mallet_crop"),
            (
                "Read a mallet mark with its edition key and repeat links.",
                "Inspect a score crop for glyph, bar, and evidence references.",
            ),
            (Parameter(("mark", "crop_ref")),),
        ),
        Tool(
            "legend",
            ("read_mallet_legend", "lookup_mallet_rule"),
            (
                "Read the edition legend clause governing a mallet glyph.",
                "Look up a glyph's printed mallet and pass instruction.",
            ),
            (Parameter(("entry", "legend_ref")),),
        ),
        Tool(
            "structure",
            ("read_repeat_structure", "inspect_repeat_fence"),
            (
                "Read repeat bounds, visible traversal notation, and take link.",
                "Inspect the printed repeat count or identify missing notation.",
            ),
            (Parameter(("repeat", "repeat_ref")),),
        ),
        Tool(
            "take",
            ("read_take_traversals", "lookup_rehearsal_pass_log"),
            (
                "Read observed traversals from an independent take log.",
                "Check the logged visit count and whether the take log is complete.",
            ),
            (Parameter(("take", "take_ref")),),
        ),
        Tool(
            "route",
            ("read_route_index", "find_mallet_route_refs"),
            (
                "Find the repeat and mallet crop indexed under a route.",
                "Read route citations and bar bounds without interpreting marks.",
            ),
            (Parameter(("route", "route_ref")),),
        ),
    ),
    (
        _task(
            "resolve_pass_scope",
            (
                "For mallet mark {mark}, use its legend and printed repeat to tell me exactly which passes get the change. Leave the parts alone.",
                "When does the change at {mark} apply on repeated traversals? Check the glyph rule against the repeat count, and flag uncertainty.",
                "Read notation mark {mark}: all traversals, one valid pass, or not enough to apply it? Use the score and its key, not the take log.",
            ),
            _CROP,
            Call("legend", entry="{print_view.legend}", save_as="rule_view"),
            Call("structure", repeat="{print_view.repeat}", save_as="repeat_view"),
            Assistant(
                (
                    "At bar {print_view.change_bar}, within repeat {repeat_view.bars}: {reading}.",
                )
            ),
        ),
        _task(
            "legend_clause",
            (
                "Quote mallet legend entry {legend}; don't decide if the pass exists.",
                "Read the literal rule at mallet key {legend}, without checking repeat structure.",
                "What does the edition say about the glyph defined at {legend}? Just the clause.",
            ),
            Call("legend", entry="{legend}"),
            Assistant(("Edition {result.edition}, {result.glyph}: {result.rule}",)),
        ),
        _task(
            "printed_route",
            (
                "What repeat instructions are visible in score block {repeat}? Don't look up a mallet rule.",
                "Find the printed return count or count limitation for repeat {repeat}; I don't want rehearsal observations.",
                "Read repeat block {repeat}: give the bounds and exactly what the score says about traversals.",
            ),
            _STRUCTURE,
            Assistant(("Bars {repeat_view.bars}. {repeat_view.notation}",)),
        ),
        _task(
            "compare_take",
            (
                "Verify printed repeat {repeat} against the linked take log. Does the take match the notated traversal count?",
                "For repeat {repeat}, compare the visible count with what the rehearsal take recorded; flag incomplete evidence.",
                "Compare score block {repeat} with its recorded take to see if the number of traversals agrees. No part edits.",
            ),
            _STRUCTURE,
            Call("take", take="{repeat_view.take}"),
            Assistant(("For bars {repeat_view.bars}, {check}.",)),
        ),
        _task(
            "take_only",
            (
                "How many times did the players traverse the block in take {take}? I don't need the printed repeat.",
                "Read the observed passes in take log {take}; say whether the count is complete.",
                "Give me the logged traversal count for take {take}, not the prescribed number.",
            ),
            Call("take", take="{take}"),
            Assistant(("Take {take} logged {result}.",)),
        ),
        _task(
            "route_citations",
            (
                "No part changes approved yet. Find the repeat block and mallet crop indexed under route {route}.",
                "Which score references go with route {route}? List them without applying a mallet instruction.",
                "Look up the score citations for {route}; I need the repeat and mark IDs, not a ruling about which passes change.",
            ),
            Call("route", route="{route}"),
            Assistant(
                (
                    "Edition {result.edition}, bars {result.bars}: repeat {result.repeat}, mark {result.mark}. Nothing changed.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "crop": (direct_case, _crop),
    "legend": (direct_case, _legend),
    "structure": (direct_case, _structure),
    "take": (direct_case, _take),
    "route": (direct_case, _route),
}
