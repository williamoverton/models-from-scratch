"""Interpret card overlays using the right edition and a separate cancellation memo."""

from itertools import permutations
import random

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


_GLYPHS = ("ring", "cross", "bar")
_EDITION_NAMES = ("Ash", "Bay", "Cedar", "Elm", "Fir", "Larch")
_ITEMS = ("punch", "ruler", "compass", "scissors", "stapler", "brush", "pen")


def _legends():
    rng = random.Random(45219)
    meanings = list(permutations(("header void", "line void", "decorative")))
    rng.shuffle(meanings)
    return {
        edition: dict(zip(_GLYPHS, rules))
        for edition, rules in zip(_EDITION_NAMES, meanings)
    }


_LEGENDS = _legends()


def _loans():
    rng = random.Random(45223)
    keys = rng.sample(range(0x1000, 0x10000), 720)
    for key, scan in zip(keys[:360], keys[360:]):
        edition = rng.choice(_EDITION_NAMES)
        glyphs = {meaning: glyph for glyph, meaning in _LEGENDS[edition].items()}
        items = tuple(rng.sample(_ITEMS, 2))
        scope = rng.choice(("whole loan", *items, "none"))
        memo = (
            scope
            if rng.randrange(3)
            else rng.choice(("whole loan", *items, "none", "missing"))
        )
        meaning = (
            "decorative"
            if scope == "none"
            else "header void"
            if scope == "whole loan"
            else "line void"
        )
        span = (
            "header"
            if scope == "whole loan"
            else scope
            if scope in items
            else rng.choice(("header", *items, "between lines"))
        )
        glyph = glyphs[meaning]
        # A damaged scan can disagree with the separately sampled desk memo.
        if rng.randrange(3) == 0:
            glyph = rng.choice((*_GLYPHS, "smear"))
            span = rng.choice(("header", *items, "between lines"))
        yield f"{key:x}", (f"{scan:x}", edition, glyph, span, items, memo)


def _scope(meaning, span, items):
    if meaning == "decorative":
        return "none"
    if meaning == "header void" and span == "header":
        return "whole loan"
    if meaning == "line void" and span in items:
        return span
    return None


_LOANS = dict(_loans())


def _overlay(loan):
    scan, edition, glyph, span, _, _ = _LOANS[loan]
    return {"scan": scan, "edition": edition, "glyph": glyph, "over": span}


def _legend(edition, glyph):
    return {"meaning": _LEGENDS[edition].get(glyph, "unreadable or not in legend")}


def _memo(loan):
    return {"void": _LOANS[loan][5]}


def _ledger(loan):
    return {"open_items": ", ".join(_LOANS[loan][4])}


def _reconcile(loan, scan):
    filed, edition, glyph, span, items, memo = _LOANS[loan]
    if scan != filed:
        return {"finding": "scan not linked; retain all lines"}
    scope = _scope(_LEGENDS[edition].get(glyph), span, items)
    if scope is None:
        return {
            "finding": "glyph or placement does not establish scope; retain all lines"
        }
    if memo == "missing":
        return {"finding": "cancellation memo missing; retain all lines"}
    if scope != memo:
        return {"finding": f"overlay says {scope}, memo says {memo}; retain all lines"}
    if scope == "none":
        return {"finding": "no void; retain both lines"}
    if scope == "whole loan":
        return {"finding": "whole-loan void corroborated"}
    other = next(item for item in items if item != scope)
    return {"finding": f"void corroborated for {scope} only; retain {other}"}


def _cases(rng, count):
    loans = tuple(_LOANS)
    for _ in range(count):
        loan = rng.choice(loans)
        _, edition, glyph, _, _, _ = _LOANS[loan]
        yield {"loan": loan, "edition": edition, "glyph": glyph}


_LOAN = Parameter(("loan", "transaction_ref"))
_SCAN = Parameter(("scan", "overlay_ref"))
_EDITION = Parameter(("edition", "card_printing"))
_GLYPH = Parameter(("glyph", "symbol"))
_OVERLAY = Call("overlay", loan="{loan}", save_as="overlay")


def _loan_read(tool, prompts, answer):
    return Task(
        tool,
        ((User(prompts), Call(tool, loan="{loan}"), Assistant((answer,))),),
        _cases,
    )


SCHEMA = Schema(
    id="stationery_lending_punch_void_overlay_interpretation",
    offer_all_tools=True,
    tools=(
        Tool(
            "overlay",
            ("inspect_void_overlay", "read_punch_card_scan"),
            (
                "Read the overlay, edition and position from a loan card.",
                "Find the scan and raw glyph placement for a loan.",
            ),
            (_LOAN,),
        ),
        Tool(
            "legend",
            ("read_edition_legend", "look_up_overlay_glyph"),
            (
                "Look up a glyph in one edition's legend.",
                "Read the scope rule for a printing and symbol.",
            ),
            (_EDITION, _GLYPH),
        ),
        Tool(
            "memo",
            ("read_cancellation_memo", "get_desk_void_record"),
            (
                "Read the independently filed cancellation scope for a loan.",
                "Show the desk memo, not the card overlay.",
            ),
            (_LOAN,),
        ),
        Tool(
            "ledger",
            ("read_open_loan_lines", "list_register_items"),
            (
                "List the currently open ledger lines.",
                "Read the loan's recorded items without interpreting marks.",
            ),
            (_LOAN,),
        ),
        Tool(
            "reconcile",
            ("check_overlay_and_memo", "verify_void_scope"),
            (
                "Apply the edition legend and placement; compare the memo. Never edit.",
                "Check an exact scan against the independent memo; flag unresolved scopes.",
            ),
            (_LOAN, _SCAN),
        ),
    ),
    tasks=(
        _loan_read(
            "overlay",
            (
                "What is physically overprinted on loan card {loan}, and where does it land?",
                "Show me the scan reference, printing and glyph placement for {loan}.",
                "Read the raw overlay on {loan} without interpreting the void.",
            ),
            "Scan {result.scan}, {result.edition} edition: {result.glyph} over {result.over}.",
        ),
        Task(
            "legend",
            (
                (
                    User(
                        (
                            "In the {edition} card edition, what does the {glyph} overlay mean by the legend?",
                            "Look up {glyph} in the {edition} printing's key, not on any specific loan.",
                            "What scope rule does the {edition} legend give for {glyph}?",
                        )
                    ),
                    Call("legend", edition="{edition}", glyph="{glyph}"),
                    Assistant(("Legend: {result.meaning}.",)),
                ),
            ),
            _cases,
        ),
        _loan_read(
            "memo",
            (
                "What cancellation scope is in the desk memo for loan {loan}? Don't infer from the mark.",
                "Read the separately filed memo for {loan}; what does it say was voided?",
                "For {loan}, give me only the memo's void scope, if recorded.",
            ),
            "Desk memo void scope: {result.void}.",
        ),
        _loan_read(
            "ledger",
            (
                "Which lines are open as recorded for loan {loan}? Don't interpret overprints.",
                "List the items still on the ledger for {loan}, before any void review.",
                "Show me the current register entries for {loan}, not a corrected view.",
            ),
            "Ledger still lists: {result.open_items}.",
        ),
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "Check which lines on {loan} are verifiably void. Use its overlay and the memo; retain anything unresolved.",
                            "For {loan}, reconcile the scan with the desk memo under the right edition. Report only.",
                            "Does the overlay for {loan} establish any voids once checked against the separate memo? Don't change records.",
                        )
                    ),
                    _OVERLAY,
                    Call("reconcile", loan="{loan}", scan="{overlay.scan}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("overlay", _overlay),
        ("legend", _legend),
        ("memo", _memo),
        ("ledger", _ledger),
        ("reconcile", _reconcile),
    )
}
