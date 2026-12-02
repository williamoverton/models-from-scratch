"""Resolve scoped ditto marks in hobby timetable typography without editing it."""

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


VALUES = (
    "Oak",
    "Pear",
    "Lime",
    "Rose",
    "Ivy",
    "Yew",
    "Elm",
    "Ash",
    "Pine",
    "Beech",
    "Alder",
)


def _fixtures():
    rng = Random(41012)
    strips, cards = {}, {}
    styles = {
        f"{name}-{rev}": (
            rng.choice(("=", "~", "〃")),
            rng.choice(("|", "/")),
            rng.choice((True, False)),
            rng.choice(("H", "N", "neither")),
        )
        for name in ("Wren", "Fern", "Pearl", "Moss", "Lily", "Elm", "Fawn", "Lark")
        for rev in range(1, 25)
    }
    for _ in range(720):
        strip = f"s{rng.getrandbits(40):010x}"
        card = f"c{rng.getrandbits(40):010x}"
        style = rng.choice(tuple(styles))
        ditto, reset, _, _ = styles[style]
        target, other = rng.sample(("H", "N"), 2)
        anchor, alternate, decoy = rng.sample(VALUES, 3)
        cells = [
            (other, decoy),
            (target, anchor),
            (other, rng.choice((ditto, alternate))),
        ]
        event = rng.choice(
            (
                "continue",
                "reset",
                "secondary",
                "blank",
                "reseed",
                "other_only",
                "unclear",
            )
        )
        if event == "reset":
            cells.append(("", reset))
        elif event == "secondary":
            cells.append(("", "/" if reset == "|" else "|"))
        elif event == "blank":
            cells.append((target, "_"))
        elif event == "reseed":
            cells.extend((("", reset), (target, alternate)))
        elif event == "other_only":
            cells.pop(1)
        elif event == "unclear":
            cells.append((target, "?"))
        else:
            cells.append((target, ditto))
        if rng.random() < 0.5:
            cells.append((other, ditto))
        cells.append((target, ditto))
        # The editor's card is sampled from independently plausible readings, not the resolver.
        cards[card] = rng.choice(
            (anchor, anchor, alternate, decoy, "unresolved", "unresolved", "not filed")
        )
        strips[strip] = (
            style,
            card,
            cells,
            rng.choice(
                (
                    "approval absent",
                    "target substitution unspecified",
                    "transcription only; no edit authority",
                )
            ),
        )
    return styles, strips, cards


STYLES, STRIPS, CARDS = _fixtures()


def _raw_cells(cells):
    return " ".join(f"{lane}:{glyph}" if lane else glyph for lane, glyph in cells)


def _strip(strip):
    style, card, cells, _ = STRIPS[strip]
    return {"style": style, "cells": _raw_cells(cells), "card": card}


def _style(style):
    ditto, reset, blank_clears, secondary = STYLES[style]
    other = "/" if reset == "|" else "|"
    return {
        "ditto": ditto,
        "reset": f"{reset} clears both lanes",
        "secondary": f"{other} clears {secondary}"
        if secondary != "neither"
        else f"{other} is decorative",
        "scope": "H and N carry separately",
        "blank": "clears its lane" if blank_clears else "leaves its lane unchanged",
        "unclear": "blocks its lane until a literal",
    }


def _card(card):
    return {"editor_reading": CARDS[card]}


def _notes(strip):
    _, _, cells, _ = STRIPS[strip]
    return {
        "note_cells": _raw_cells(
            [(lane, glyph) for lane, glyph in cells if lane in ("N", "")]
        )
    }


def _scope(strip):
    return {"scope": STRIPS[strip][-1]}


def _inherit(cells, style):
    ditto, reset, blank_clears, secondary = STYLES[style]
    source = {}
    reason = dict.fromkeys(("H", "N"), "there is no earlier literal in that lane")
    for index, (lane, glyph) in enumerate(cells[:-1], 1):
        if not lane:
            if glyph == reset:
                source.clear()
                reason = dict.fromkeys(
                    reason, f"divider at slot {index} clears both lanes"
                )
            elif secondary != "neither":
                source.pop(secondary, None)
                reason[secondary] = (
                    f"divider at slot {index} clears the {secondary} lane"
                )
        elif glyph == "?" or (glyph == "_" and blank_clears):
            source.pop(lane, None)
            reason[lane] = (
                f"illegible cell at slot {index} blocks that lane"
                if glyph == "?"
                else f"blank at slot {index} clears that lane in this style"
            )
        elif glyph not in (ditto, "_"):
            source[lane] = (glyph, index)
    lane = cells[-1][0]
    if lane not in source:
        return "unresolved", f"The last {lane} mark is unresolved: {reason[lane]}."
    value, index = source[lane]
    return (
        value,
        f"The last {lane} mark inherits {value} from slot {index} in the same lane.",
    )


def _cases(rng, count):
    for strip in rng.sample(tuple(STRIPS), count):
        style, card, cells, _ = STRIPS[strip]
        value, finding = _inherit(cells, style)
        recorded = CARDS[card]
        if recorded == "not filed":
            check = "No editor reading is filed, so I can't cross-check it."
        elif recorded == value:
            check = "The editor's card agrees."
        else:
            check = f"The editor's card instead says {recorded}; the readings disagree."
        yield {"strip": strip, "style": style, "finding": finding, "check": check}


def _style_cases(rng, count):
    for style in rng.sample(tuple(STYLES), count):
        yield {"style": style}


def _lookup(tool, prompts, reply, *, cases=_cases, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), cases
    )


STRIP = Parameter(("strip", "line_ref"))
READ_STRIP = Call("strip", strip="{strip}", save_as="scan")
READ_STYLE = Call("style", style="{scan.style}")
SCHEMA = Schema(
    id="railway_timetable_display_footnote_inheritance_break",
    offer_all_tools=True,
    tools=(
        Tool(
            "strip",
            ("read_ditto_strip", "typography_scan"),
            (
                "Read the ordered H heading and N footnote cells, dividers, and archive links.",
                "Get indexed-by-position H/N glyphs and the exact style and editor card references.",
            ),
            (STRIP,),
        ),
        Tool(
            "style",
            ("read_ditto_style", "inheritance_rules"),
            (
                "Read ditto glyph and divider/blank rules for one typography style.",
                "Get the glyph meanings and carry boundaries of a named style.",
            ),
            (Parameter(("style", "style_ref")),),
        ),
        Tool(
            "card",
            ("read_editor_card", "independent_transcription"),
            (
                "Read the editor's independent interpretation of the final mark.",
                "Look up the archived editor reading by card reference.",
            ),
            (Parameter(("card", "editor_ref")),),
        ),
        Tool(
            "notes",
            ("footnote_glyphs", "scan_note_lane"),
            (
                "Read raw N footnote glyphs and their separators only.",
                "Extract the note lane exactly as printed.",
            ),
            (STRIP,),
        ),
        Tool(
            "scope",
            ("read_typography_scope", "inspect_edit_authority"),
            (
                "Read the strip's substitution and edit-authority status.",
                "Check the strip's recorded correction scope.",
            ),
            (STRIP,),
        ),
    ),
    tasks=(
        Task(
            "inherit",
            (
                (
                    User(
                        (
                            "Resolve the final ditto on {strip} using its own typography rules.",
                            "What does the last inheritance mark on {strip} carry, if anything?",
                            "Trace the last ditto on {strip} to its source or tell me what broke the chain.",
                        )
                    ),
                    READ_STRIP,
                    READ_STYLE,
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_card",
            (
                (
                    User(
                        (
                            "Resolve the final ditto on {strip} and compare it with the linked editor card.",
                            "Does the independent transcription agree with the styled reading of the last mark on {strip}?",
                            "Check the carry rules for the last mark on {strip}, then cross-check the editor's reading.",
                        )
                    ),
                    READ_STRIP,
                    READ_STYLE,
                    Call("card", card="{scan.card}", save_as="editor"),
                    Assistant(("{finding} {check}",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "notes",
            (
                "Copy the note lane as printed on {strip}; don't expand anything.",
                "Show raw N glyphs and dividers from {strip}.",
                "What are the literal footnote glyphs and separators on {strip}?",
            ),
            "{result.note_cells}",
            strip="{strip}",
        ),
        _lookup(
            "scope",
            (
                "I was told to fix the dittos on {strip}, but wasn't given a substitution. Check the correction scope first.",
                "Before changing {strip}, see what edit authority is on record; I have no approval.",
                "Can you check whether any corrections to {strip} are authorized? Don't replace marks yet.",
            ),
            "{result.scope}. No typography changed.",
            strip="{strip}",
        ),
        _lookup(
            "style",
            (
                "What are the carry and divider rules in {style}?",
                "Read the named style {style}; no strip lookup.",
                "Which glyphs are ditto, reset or unclear in {style}, and what's its blank rule?",
            ),
            "Ditto {result.ditto}. {result.reset}; {result.secondary}. Blank {result.blank}; ? {result.unclear}. {result.scope}.",
            cases=_style_cases,
            style="{style}",
        ),
    ),
)
SIMULATIONS = {
    "strip": (direct_case, _strip),
    "style": (direct_case, _style),
    "card": (direct_case, _card),
    "notes": (direct_case, _notes),
    "scope": (direct_case, _scope),
}
