from functools import partial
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


def _edition(grid):
    rng = Random(f"printed edition:{grid}")
    return rng.randint(5, 9), rng.choice((90, 180, 270))


def edition(grid):
    size, angle = _edition(grid)
    return {"side": size, "cw": angle}


def _printed_scope(grid, display_line):
    size, angle = _edition(grid)
    axis, text = display_line.split()
    line = int(text)
    if angle == 180:
        return f"{axis} {size + 1 - line}"
    if axis == "row":
        return f"column {line if angle == 90 else size + 1 - line}"
    return f"row {size + 1 - line if angle == 90 else line}"


def translate(grid, display_line):
    return {"printed_line": _printed_scope(grid, display_line)}


def _labels(grid):
    size, _ = _edition(grid)
    rng = Random(f"clue typeset:{grid}")
    return rng.sample(range(21, 100), 2 * size)


def clue(grid, printed_line):
    size, _ = _edition(grid)
    axis, text = printed_line.split()
    number = _labels(grid)[int(text) - 1 + (size if axis == "column" else 0)]
    return {"clue": f"K{number}"}


def caption(grid, display_line):
    size, angle = _edition(grid)
    labels = _labels(grid)
    rows, columns = labels[:size], labels[size:]
    # Caption strips in the viewer come from a separate upload. A strip may be offset.
    display_rows, display_columns = {
        90: (columns, rows[::-1]),
        180: (rows[::-1], columns[::-1]),
        270: (columns[::-1], rows),
    }[angle]
    axis, text = display_line.split()
    strip = display_rows if axis == "row" else display_columns
    shift = Random(f"caption upload:{grid}:{axis}").choice((0, 0, 0, 0, -1, 1))
    return {"caption": f"K{strip[(int(text) - 1 + shift) % size]}"}


def _agrees(grid, display_line, printed_line):
    return clue(grid, printed_line)["clue"] == caption(grid, display_line)["caption"]


def annotate(grid, display_line, printed_line):
    if _printed_scope(grid, display_line) != printed_line or not _agrees(
        grid, display_line, printed_line
    ):
        return {"status": "not drafted"}
    return {"draft_note": f"display {display_line} = print {printed_line}"}


def cases(rng, count, agrees=None):
    for _ in range(count):
        while True:
            grid = f"PG-{rng.getrandbits(28):07x}"
            size, _ = _edition(grid)
            line = f"{rng.choice(('row', 'column'))} {rng.randint(1, size)}"
            if (
                agrees is None
                or _agrees(grid, line, _printed_scope(grid, line)) == agrees
            ):
                break
        yield {"grid": grid, "line": line}


KEY = (Parameter(("grid", "puzzle_ref")),)
DISPLAY = Parameter(("display_line", "viewer_scope"))
PRINT = Parameter(("printed_line", "page_scope"))
EDITION = Call("edition", grid="{grid}")
MAP = Call("translate", save_as="mapping", grid="{grid}", display_line="{line}")
CLUE = Call(
    "clue", save_as="print_clue", grid="{grid}", printed_line="{mapping.printed_line}"
)
CAPTION = Call("caption", save_as="view", grid="{grid}", display_line="{line}")
TAG = User(
    (
        "For {grid}, draft a scope note for display {line} only if its caption matches the corresponding print clue.",
        "Annotate display {line} on {grid} with its printed scope, but only if both clue codes match.",
        "On {grid}, compare the rotated caption for {line} to its mapped print clue; draft the mapping only on a match.",
    )
)

SCHEMA = Schema(
    "puzzle_grid_clue_scope",
    (
        Tool(
            "edition",
            ("grid_orientation", "read_puzzle_edition"),
            (
                "Read grid size and clockwise display rotation from print.",
                "Get the rotation and side length of the puzzle.",
            ),
            KEY,
        ),
        Tool(
            "translate",
            ("display_to_print", "resolve_grid_line"),
            (
                "Map a display row or column (1-based) to its printed scope.",
                "Undo the rotation for one viewer line.",
            ),
            (*KEY, DISPLAY),
        ),
        Tool(
            "clue",
            ("read_print_clue", "page_clue_code"),
            (
                "Look up the clue code at a printed row or column.",
                "Read the typeset clue for a printed scope.",
            ),
            (*KEY, PRINT),
        ),
        Tool(
            "caption",
            ("read_viewer_caption", "display_clue_badge"),
            (
                "Read the uploaded caption code at a display row or column.",
                "Get the live-view label from the mocked viewer strip.",
            ),
            (*KEY, DISPLAY),
        ),
        Tool(
            "annotate",
            ("draft_scope_note", "stage_grid_mapping"),
            (
                "Draft a display-to-print note after clue codes agree.",
                "Stage a verified scope annotation, without changing clues.",
            ),
            (*KEY, DISPLAY, PRINT),
        ),
    ),
    (
        Task(
            "rotation",
            (
                (
                    User(
                        (
                            "How is the display of {grid} rotated from print?",
                            "What's the side length and display turn for {grid}?",
                            "Read the edition orientation for {grid}.",
                        )
                    ),
                    EDITION,
                    Assistant(
                        (
                            "{result.side}×{result.side} grid, turned {result.cw}° clockwise from print.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "printed_clue",
            (
                (
                    User(
                        (
                            "Read the clue code printed at {line} on {grid}.",
                            "For the printed edition of {grid}, what's the clue at {line}?",
                            "I want the typeset {line} clue code on {grid}, not the rotated caption.",
                        )
                    ),
                    Call("clue", grid="{grid}", printed_line="{line}"),
                    Assistant(("Printed {line}: {result.clue}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "view_caption",
            (
                (
                    User(
                        (
                            "What code does the display actually show for {line} on {grid}?",
                            "Read the viewer caption at display {line} on {grid}.",
                            "Give me the uploaded label on {grid} beside display {line}.",
                        )
                    ),
                    CAPTION,
                    Assistant(("Display {line}: {view.caption}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "mapped_clue",
            (
                (
                    User(
                        (
                            "What printed clue corresponds to display {line} on {grid}?",
                            "On {grid}, map display {line} to print and read its clue code.",
                            "Give me the print line and typeset clue for rotated {line} on {grid}; no edits.",
                        )
                    ),
                    MAP,
                    CLUE,
                    Assistant(
                        (
                            "Display {line} maps to printed {mapping.printed_line}: {print_clue.clue}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "unspecified_frame",
            (
                (
                    User(
                        (
                            "Tag the clue at {line} on {grid}.",
                            "Could you annotate {line} in {grid}?",
                            "Add a scope note for {grid}, {line}.",
                        )
                    ),
                    EDITION,
                    Assistant(
                        (
                            "The viewer is rotated {result.cw}° from print. Did you mean printed or display {line}? Nothing drafted.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "matched_annotation",
            (
                (
                    TAG,
                    MAP,
                    CLUE,
                    CAPTION,
                    Call(
                        "annotate",
                        grid="{grid}",
                        display_line="{line}",
                        printed_line="{mapping.printed_line}",
                    ),
                    Assistant(
                        ("Both show {view.caption}. Drafted: {result.draft_note}.",)
                    ),
                ),
            ),
            partial(cases, agrees=True),
        ),
        Task(
            "caption_conflict",
            (
                (
                    TAG,
                    MAP,
                    CLUE,
                    CAPTION,
                    Assistant(
                        (
                            "Display {line} shows {view.caption}, but printed {mapping.printed_line} is {print_clue.clue}. Nothing drafted.",
                        )
                    ),
                ),
            ),
            partial(cases, agrees=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("edition", edition),
        ("translate", translate),
        ("clue", clue),
        ("caption", caption),
        ("annotate", annotate),
    )
}
