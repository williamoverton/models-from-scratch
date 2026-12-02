"""Estimate poster span from clerical width evidence without altering any display."""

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


def _span(rows, limits):
    widths = [[limits[item] for item in row] for row in rows]
    lower = max(sum(lo for lo, _ in row) for row in widths)
    if any(hi is None for row in widths for _, hi in row):
        return lower, None
    return lower, max(sum(hi for _, hi in row) for row in widths)


def _ledgers():
    rng = Random(49166)
    inspector = Random(27346)
    codes = iter(rng.sample(range(10000, 99999), 1440))
    sets, boards, cards, tapes = {}, {}, {}, {}
    for _ in range(360):
        exhibit, board, widths, tape = (str(next(codes)) for _ in range(4))
        letters = tuple(rng.sample(tuple("ABCDEFGH"), 3))
        limit = rng.choice(range(45, 126, 5))
        plan = (letters[:2], letters[2:])
        real = {item: rng.randint(18, 50) for item in letters}
        limits = {}
        for item, width in real.items():
            form = rng.choice(("measured", "measured", "range", "min", "unknown"))
            if form == "measured":
                limits[item] = (width, width)
            elif form == "range":
                limits[item] = (width - rng.randint(3, 12), width + rng.randint(3, 12))
            elif form == "min":
                limits[item] = (width - rng.randint(1, 5), None)
            else:
                limits[item] = (0, None)
        # The separately filed tape check is explicitly for the approved layout.
        observed = dict(real)
        if inspector.random() < 0.22:
            observed[letters[0]] += inspector.randint(12, 24)
        tape_span = max(sum(observed[item] for item in row) for row in plan)
        tape_limit = limit + inspector.choice((0, 0, 0, 0, -4, 3))
        sets[exhibit] = {"board": board, "widths": widths, "tape": tape}
        boards[board] = (exhibit, limit, plan)
        cards[widths] = (exhibit, limits)
        tapes[tape] = (exhibit, tape_limit, tape_span)
    return sets, boards, cards, tapes


_SETS, _BOARDS, _CARDS, _TAPES = _ledgers()


def _index(exhibit):
    return _SETS[exhibit]


def _interval(lower, upper):
    if lower == upper:
        return str(lower)
    if upper is None:
        return f"{lower} minimum; no upper bound" if lower else "no width evidence"
    return f"{lower}–{upper}"


def _span_text(lower, upper):
    if upper is None:
        return f"at least {lower} cm, no proven upper bound"
    return f"{_interval(lower, upper)} cm"


def _read_widths(widths):
    _, limits = _CARDS[widths]
    return {
        "cm": "; ".join(
            f"{item}: {_interval(*bounds)}" for item, bounds in limits.items()
        )
    }


def _read_board(board):
    _, limit, plan = _BOARDS[board]
    return {"width_cm": limit, "rows": " / ".join(" + ".join(row) for row in plan)}


def _estimate(board, widths, layout):
    exhibit, capacity, plan = _BOARDS[board]
    owner, limits = _CARDS[widths]
    if exhibit != owner:
        return {
            "finding": "The board and width records cover different displays. Fit isn't verified."
        }
    if layout not in ("one row", "approved layout"):
        return {
            "finding": "Choose 'one row' or 'approved layout'; no other layout is assessed."
        }
    rows = (tuple(limits),) if layout == "one row" else plan
    lo, hi = _span(rows, limits)
    if lo > capacity:
        outcome = "certain overflow"
    elif hi is not None and hi <= capacity:
        outcome = "certain fit"
    else:
        outcome = "uncertain; these bounds allow fit and overflow"
    return {
        "finding": f"{layout.capitalize()}: {_span_text(lo, hi)} against {capacity} cm usable width: {outcome}."
    }


def _verify(board, widths, tape):
    exhibit, capacity, plan = _BOARDS[board]
    owner, limits = _CARDS[widths]
    measured_for, measured_capacity, measured_span = _TAPES[tape]
    if owner != exhibit or measured_for != exhibit:
        return {
            "finding": "The tape, board and width references don't identify the same display. No verification."
        }
    lo, hi = _span(plan, limits)
    conflicts = []
    if measured_capacity != capacity:
        conflicts.append(
            f"taped board width differs from {capacity} cm on the board record"
        )
    if measured_span < lo or (hi is not None and measured_span > hi):
        conflicts.append(
            f"taped span falls outside the recorded bounds ({_span_text(lo, hi)})"
        )
    finding = (
        "; ".join(conflicts)
        if conflicts
        else "consistent with the recorded width and span bounds"
    )
    return {
        "finding": f"Approved layout tape check: {measured_span} cm span, {measured_capacity} cm usable. {finding.capitalize()}."
    }


def _cases(rng, count):
    for exhibit in rng.sample(tuple(_SETS), count):
        yield {"exhibit": exhibit, **_SETS[exhibit]}


_BOARD = Parameter(("board", "board_ref"))
_WIDTHS = Parameter(("widths", "width_card"))

SIMULATIONS = {
    "index": (direct_case, _index),
    "board": (direct_case, _read_board),
    "widths": (direct_case, _read_widths),
    "estimate": (direct_case, _estimate),
    "verify": (direct_case, _verify),
}

SCHEMA = Schema(
    id="science_fair_poster_board_capacity_bounds",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("find_display_inventory", "find_exhibit_refs"),
            (
                "Find board, width card and tape references for a display.",
                "Get inventory links by exhibit ID.",
            ),
            (Parameter(("exhibit", "display_id")),),
        ),
        Tool(
            "board",
            ("read_display_board", "view_board_layout"),
            (
                "Read usable width and the approved row layout.",
                "Show board capacity and allowed row grouping.",
            ),
            (_BOARD,),
        ),
        Tool(
            "widths",
            ("read_poster_widths", "view_width_evidence"),
            (
                "Read measured widths and partial bounds in cm.",
                "List known, bounded and missing widths.",
            ),
            (_WIDTHS,),
        ),
        Tool(
            "estimate",
            ("estimate_board_fit", "compare_span_bounds"),
            (
                "Classify fit using span bounds; layout is 'one row' or 'approved layout'.",
                "Compare bounded poster span to usable width for 'one row' or 'approved layout'.",
            ),
            (_BOARD, _WIDTHS, Parameter(("layout", "layout_mode"))),
        ),
        Tool(
            "verify",
            ("audit_board_tape_check", "verify_layout_measurements"),
            (
                "Compare an independent approved-layout tape check to board and width records.",
                "Check taped span and usable width against the approved-layout estimate.",
            ),
            (_BOARD, _WIDTHS, Parameter(("tape", "tape_ref"))),
        ),
    ),
    tasks=(
        Task(
            "single_row_fit",
            (
                (
                    User(
                        (
                            "From the inventory for exhibit {exhibit}, do all posters fit in one row? Use proven bounds for missing widths.",
                            "Check one-row capacity for exhibit {exhibit}. Tell me whether the evidence proves fit, overflow or neither.",
                            "If exhibit {exhibit}'s posters are set side by side in one row, can we be sure they fit? No display changes.",
                        )
                    ),
                    Call("index", exhibit="{exhibit}", save_as="refs"),
                    Call(
                        "estimate",
                        board="{refs.board}",
                        widths="{refs.widths}",
                        layout="one row",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "approved_layout_fit",
            (
                (
                    User(
                        (
                            "Check the approved layout for exhibit {exhibit}, not a single row. Use width bounds and flag uncertainty.",
                            "Does exhibit {exhibit} fit its board under the approved layout? Use the widest row and no guessed widths.",
                            "For exhibit {exhibit}, assess only the approved row grouping. Is fit proven, ruled out or unresolved?",
                        )
                    ),
                    Call("index", exhibit="{exhibit}", save_as="refs"),
                    Call(
                        "estimate",
                        board="{refs.board}",
                        widths="{refs.widths}",
                        layout="approved layout",
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_board_specs",
            (
                (
                    User(
                        (
                            "Look up the usable width and approved grouping on board record {board}. Don't assess fit.",
                            "What width and row layout are listed for board {board}? I only need the record.",
                            "Read board {board}'s specs: usable width and which posters share each row.",
                        )
                    ),
                    Call("board", board="{board}"),
                    Assistant(("{result.width_cm} cm usable. Rows: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "width_card_is_not_fit",
            (
                (
                    User(
                        (
                            "Only read width card {widths}. Can it prove fit without a board width?",
                            "Read only the dimensions on card {widths}. I don't have usable board width; can we settle fit?",
                            "I only have width card {widths}; list what is known and say whether that's enough to settle fit.",
                        )
                    ),
                    Call("widths", widths="{widths}"),
                    Assistant(
                        (
                            "Width evidence (cm): {result.cm}. Without usable board width, these figures can't establish fit.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_tape",
            (
                (
                    User(
                        (
                            "Reconcile tape check {tape} for the approved layout with board record {board} and width card {widths}.",
                            "Audit {tape} against {board} and {widths}. Does the taped usable width and widest row agree with the records?",
                            "Use tape ref {tape} to verify the approved-layout figures from board {board} and card {widths}; flag discrepancies.",
                        )
                    ),
                    Call("verify", board="{board}", widths="{widths}", tape="{tape}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
    ),
)
