"""Rigid puzzle-piece placements with separate reflection and face-mark rules."""

from functools import partial
from hashlib import blake2s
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


_GRID = tuple((x, y) for y in range(6) for x in range(6))
# Cell zero carries the mark; L and P have it only on the front.
_PIECES = {
    "L": (((0, 0), (0, 1), (0, 2), (1, 2)), False),
    "S": (((1, 0), (2, 0), (0, 1), (1, 1)), True),
    "P": (((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)), False),
}
_MOVES = tuple(
    (piece, angle, face, anchor)
    for piece in _PIECES
    for angle in (0, 90, 180, 270)
    for face in ("front", "back")
    for anchor in _GRID
)


def _cell(cell):
    x, y = cell
    return f"{chr(65 + x)}{y + 1}"


def _cells(cells):
    return (
        " ".join(map(_cell, sorted(cells, key=lambda cell: (cell[1], cell[0]))))
        or "none"
    )


def _pose(move):
    piece, angle, face, anchor = move
    return f"{piece}/{angle}/{face}/{_cell(anchor)}"


def _parse(pose):
    piece, angle, face, anchor = pose.split("/")
    return piece, int(angle), face, (ord(anchor[0]) - 65, int(anchor[1:]) - 1)


def _transform(move):
    piece, angle, face, (left, top) = move
    if angle % 90:
        raise ValueError("rotation must be a multiple of 90 degrees")
    turns = (angle % 360) // 90
    shape, double_marked = _PIECES[piece]
    turned = []
    for x, y in shape:
        if face == "back":
            x = -x
        for _ in range(turns):
            x, y = -y, x
        turned.append((x, y))
    x0 = min(x for x, _ in turned)
    y0 = min(y for _, y in turned)
    cells = tuple((left + x - x0, top + y - y0) for x, y in turned)
    return cells, cells[0] if double_marked or face == "front" else None


def _fixture(board):
    rng = Random(f"placement board:{board}")
    move = rng.choice(_MOVES)
    blockers = frozenset(rng.sample(_GRID, rng.randrange(5)))
    reflection = rng.choice((True, False))
    mark_rule = rng.choice(("any", "any", "visible", "cell"))
    mark_cell = rng.choice(_GRID) if mark_rule == "cell" else None
    return move, blockers, reflection, mark_rule, mark_cell


def footprint(pose):
    cells, mark = _transform(_parse(pose))
    return {
        "cells": _cells(cells),
        "mark": _cell(mark) if mark is not None else "not visible",
    }


def board_rules(board):
    _, blockers, reflection, mark_rule, mark_cell = _fixture(board)
    return _rules_text(blockers, reflection, mark_rule, mark_cell)


def _rules_text(blockers, reflection, mark_rule, mark_cell):
    mark = "optional" if mark_rule == "any" else "must show"
    if mark_cell is not None:
        mark += f" at {_cell(mark_cell)}"
    return f"6×6; blocked {_cells(blockers)}; reflection {'allowed' if reflection else 'forbidden'}; mark {mark}"


def check_placement(board):
    move, blockers, reflection, mark_rule, mark_cell = _fixture(board)
    cells, mark = _transform(move)
    problems = []
    if not set(cells).issubset(_GRID):
        problems.append("outside grid")
    busy = blockers.intersection(cells)
    if busy:
        problems.append(f"blocked squares {_cells(busy)}")
    if move[2] == "back" and not reflection:
        problems.append("reflection forbidden")
    if mark_rule != "any" and mark is None:
        problems.append("required mark hidden")
    elif mark_cell is not None and mark != mark_cell:
        problems.append(f"mark misses {_cell(mark_cell)}")
    return {
        "rules": _rules_text(blockers, reflection, mark_rule, mark_cell),
        "pose": _pose(move),
        "cells": _cells(cells),
        "mark": _cell(mark) if mark is not None else "not visible",
        "finding": "; ".join(problems) or "fits",
    }


def _ref(board, pose):
    return blake2s(f"{board}/{pose}".encode(), digest_size=5).hexdigest()


def record_placement(board, pose):
    check = check_placement(board)
    if pose != check["pose"] or check["finding"] != "fits":
        return {"status": "not accepted"}
    return {"status": "placement accepted", "ref": _ref(board, pose)}


def survey_placement(board, ref):
    check = check_placement(board)
    if ref != _ref(board, check["pose"]) or check["finding"] != "fits":
        return {"pose": "unlocated"}
    observed = Random(f"second observer:{board}").choice(
        ("same", "same", "turned", "unseen")
    )
    if observed == "unseen":
        return {"pose": "not yet seen"}
    piece, angle, face, anchor = _parse(check["pose"])
    return {
        "pose": _pose((piece, (angle + 90) % 360, face, anchor))
        if observed == "turned"
        else check["pose"]
    }


def _board_cases(rng, count, *, fits=None, rules_only=False):
    seen = set()
    for number in rng.sample(range(100000, 999999), 14000):
        board = f"G{number}"
        move, blockers, reflection, mark_rule, mark_cell = _fixture(board)
        signature = (blockers, reflection, mark_rule, mark_cell)
        if not rules_only:
            signature += (move,)
        if signature in seen:
            continue
        check = check_placement(board)
        if fits is not None and (check["finding"] == "fits") != fits:
            continue
        seen.add(signature)
        fields = {"board": board}
        if fits:
            pose = check["pose"]
            observed = survey_placement(board, _ref(board, pose))["pose"]
            fields["audit"] = (
                "The survey agrees with the submission."
                if observed == pose
                else "The survey does not confirm the submitted pose."
            )
        yield fields
        count -= 1
        if not count:
            return


def _pose_cases(rng, count):
    for move in rng.sample(_MOVES, count):
        yield {"pose": _pose(move)}


_RULES = Call("rules", board="{board}")
_CHECK = Call("fit", save_as="fit", board="{board}")
_CONDITIONAL = User(
    (
        "If {board}'s proposed pose meets its reflection and dot rules and fits the grid, record it and verify the surveyed pose.",
        "Record the pending move on {board} only if it clears the grid, flip permission and face mark checks. Then read back the survey.",
        "Check {board}'s queued move against all placement rules. If it passes, submit it and compare with the survey.",
    )
)

SCHEMA = Schema(
    id="puzzle_geometry_piece_reflection_permission",
    offer_all_tools=True,
    tools=(
        Tool(
            "rules",
            ("read_placement_rules", "inspect_puzzle_grid"),
            (
                "Read grid bounds, blockers, flip permission and dot rule.",
                "Show the board layout constraints without testing a pose.",
            ),
            (Parameter(("board", "grid_ref")),),
        ),
        Tool(
            "footprint",
            ("transform_piece_cells", "map_rigid_footprint"),
            (
                "Map piece/clockwise degrees/face/top-left anchor to cells and visible dot; degrees must be a multiple of 90.",
                "Get cells and mark for a signed quarter-turn pose; back mirrors before rotation.",
            ),
            (Parameter(("pose", "rigid_move")),),
        ),
        Tool(
            "fit",
            ("check_proposed_placement", "test_pending_pose"),
            (
                "Compare pending pose with grid, reflection and visible mark rules.",
                "Test the queued move without recording it.",
            ),
            (Parameter(("board", "grid_ref")),),
        ),
        Tool(
            "record",
            ("record_board_placement", "submit_checked_pose"),
            (
                "Record the exact pending pose if it passes all board rules.",
                "Accept a passing placement and return its survey reference.",
            ),
            (Parameter(("board", "grid_ref")), Parameter(("pose", "rigid_move"))),
        ),
        Tool(
            "survey",
            ("read_placement_survey", "look_up_observed_pose"),
            (
                "Read independently surveyed pose for a submission reference.",
                "Look up actual observed placement by board and receipt.",
            ),
            (Parameter(("board", "grid_ref")), Parameter(("ref", "survey_ref"))),
        ),
    ),
    tasks=(
        Task(
            "rules_intake",
            (
                (
                    User(
                        (
                            "I may place a piece on {board}. Show the grid and its rules before I decide.",
                            "What squares, flip restrictions and dot requirements apply on {board}? Read only.",
                            "Pull the board constraints for {board}; don't test or record a move.",
                        )
                    ),
                    _RULES,
                    Assistant(("{result}. No move recorded.",)),
                ),
            ),
            partial(_board_cases, rules_only=True),
        ),
        Task(
            "map_rigid_move",
            (
                (
                    User(
                        (
                            "Map pose {pose} to the occupied cells and visible dot. No board check.",
                            "For piece/turn/face/anchor {pose}, where does the piece and its visible mark land?",
                            "Give me the footprint and mark at {pose}, even if it goes past a grid edge.",
                        )
                    ),
                    Call("footprint", pose="{pose}"),
                    Assistant(("Cells: {result.cells}. Dot: {result.mark}.",)),
                ),
            ),
            _pose_cases,
        ),
        Task(
            "preview_fit",
            (
                (
                    User(
                        (
                            "Can the queued piece on {board} be placed as proposed? Check without recording.",
                            "Assess the pending pose on {board} against the grid and face rules. Leave it unrecorded.",
                            "Preview {board}'s move and explain the fit, flip and mark ruling. No submission.",
                        )
                    ),
                    _CHECK,
                    Assistant(
                        (
                            "{fit.pose}: cells {fit.cells}, dot {fit.mark}. Board: {fit.rules}. Result: {fit.finding}. Nothing recorded.",
                        )
                    ),
                ),
            ),
            _board_cases,
        ),
        Task(
            "record_allowed",
            (
                (
                    _CONDITIONAL,
                    _CHECK,
                    Call("record", save_as="ack", board="{board}", pose="{fit.pose}"),
                    Call("survey", board="{board}", ref="{ack.ref}"),
                    Assistant(
                        (
                            "Submission accepted for {fit.pose}. Survey: {result.pose}. {audit}",
                        )
                    ),
                ),
            ),
            partial(_board_cases, fits=True),
        ),
        Task(
            "record_blocked",
            (
                (
                    _CONDITIONAL,
                    _CHECK,
                    Assistant(
                        (
                            "Nothing recorded for {fit.pose}: {fit.finding}. Cells {fit.cells}; dot {fit.mark}.",
                        )
                    ),
                ),
            ),
            partial(_board_cases, fits=False),
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("rules", board_rules),
        ("footprint", footprint),
        ("fit", check_placement),
        ("record", record_placement),
        ("survey", survey_placement),
    )
}
