"""Draft origami worksheet steps without inventing a missing paper state."""

from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


def previous_state(book, step):
    a, b = blake2s(f"{book}:{step}".encode(), digest_size=2).digest()
    if a % 4 == 0:
        return {
            "status": "missing",
            "detail": "No sheet orientation was saved after that step.",
        }
    return {"status": "recorded", "side": 150, "turn": b % 4 * 90}


def map_crease(line, side, turn):
    size = int(side)
    x, y, u, v = map(int, line.split(","))
    rotation = (int(turn) % 360) // 90
    points = (
        (x, y, u, v),
        (size - y, x, size - v, u),
        (size - x, size - y, size - u, size - v),
        (y, size - x, v, size - u),
    )
    return {"original": ",".join(map(str, points[rotation]))}


def draft(book, line, style):
    return {"draft": f"{book}: {style} fold along {line} (original x1,y1,x2,y2 in mm)."}


def read_crease(book, step):
    a, b, c = blake2s(f"{book}:{step}".encode(), digest_size=3).digest()
    along = 12 + a % 126
    line = f"{along},0,{along},150" if b % 2 else f"0,{along},150,{along}"
    return {"line": line, "style": ("valley", "mountain")[c % 2]}


def crease_span(line, side):
    x, y, u, v = map(int, line.split(","))
    size = int(side)
    if not all(0 <= n <= size for n in (x, y, u, v)):
        finding = "At least one endpoint is outside the sheet."
    elif (x == u and 0 < x < size and {y, v} == {0, size}) or (
        y == v and 0 < y < size and {x, u} == {0, size}
    ):
        finding = "The crease spans opposite edges through the interior."
    else:
        finding = "This is not an edge-to-edge horizontal or vertical crease through the interior."
    return {"finding": finding}


def cases_with_state(required=None):
    def generate(rng, count):
        for _ in range(count):
            while True:
                design = rng.choice(
                    ("Crane", "Fox", "Glider", "Lily", "Owl", "Star", "Turtle", "Whale")
                )
                book = f"{rng.choice(('Amber', 'Blue', 'Dotted', 'Ivory', 'Moss', 'Striped'))} {design}"
                step = str(rng.randrange(2, 20))
                if required is None or previous_state(book, step)["status"] == required:
                    break
            fold = rng.choice(("valley", "mountain"))
            axis = rng.randrange(15, 136)
            line = (
                f"{axis},0,{axis},150" if rng.randrange(2) else f"0,{axis},150,{axis}"
            )
            end = rng.choice(
                (150, 150, rng.randrange(40, 150), rng.randrange(151, 165))
            )
            yield {
                "book": book,
                "step": step,
                "style": fold,
                "line": line,
                "side": "150",
                "turn": str(rng.randrange(-8, 9) * 90),
                "test_line": f"{axis},0,{axis},{end}"
                if rng.randrange(2)
                else f"0,{axis},{end},{axis}",
            }

    return generate


CASES = cases_with_state()
DRAFT_FROM_LOG = User(
    (
        "Draft a {style} fold in {book}, using {line} as current-sheet x1,y1,x2,y2 in mm after step {step}. Use the recorded orientation to write it in original coordinates.",
        "For {book} after step {step}, prepare the next {style} crease. Line {line} is four endpoint coordinates in current-sheet mm; draft in the original frame using the saved state.",
        "Write an original-frame draft for a {style} crease on {book}. Current-sheet endpoints are {line} mm after step {step}; check that step's sheet orientation first.",
    )
)
STATE = Call("previous_state", save_as="state", book="{book}", step="{step}")
DRAFT_REPLY = Assistant(("Draft only, not saved: {result.draft}",))

SCHEMA = Schema(
    id="origami_fold_sequence_state",
    offer_all_tools=True,
    tools=(
        Tool(
            "previous_state",
            ("read_prior_sheet_state", "lookup_post_step_orientation"),
            (
                "Look up the square size and frame turn recorded after a numbered step.",
                "Read the current-to-original CCW frame orientation saved after one step, if present.",
            ),
            (P(("book", "worksheet")), P(("step", "completed_step"))),
        ),
        Tool(
            "map_crease",
            ("map_crease_to_original", "rotate_line_into_source_frame"),
            (
                "Convert current x1,y1,x2,y2 mm to original using square side mm and a signed quarter-turn angle in degrees.",
                "Map endpoints to the original square frame by a multiple of 90°, keeping the square bounds; positive turns are CCW.",
            ),
            (
                P(("line", "current_endpoints_mm")),
                P(("side", "square_side_mm")),
                P(("turn", "frame_ccw_degrees")),
            ),
        ),
        Tool(
            "draft",
            ("draft_crease_step", "compose_fold_note"),
            (
                "Draft a worksheet instruction from original-frame x1,y1,x2,y2 mm and fold style; don't save.",
                "Compose an unsaved valley or mountain fold step using original-frame endpoints.",
            ),
            (
                P(("book", "worksheet")),
                P(("line", "original_endpoints_mm")),
                P(("style", "fold_type")),
            ),
        ),
        Tool(
            "read_crease",
            ("read_logged_crease", "get_recorded_fold_line"),
            (
                "Read the crease endpoints and fold style entered at a numbered worksheet step.",
                "Retrieve a logged fold in original coordinates rather than the post-step orientation.",
            ),
            (P(("book", "worksheet")), P(("step", "fold_step"))),
        ),
        Tool(
            "crease_span",
            ("check_crease_span", "test_axis_fold_reach"),
            (
                "Check whether an axis-aligned x1,y1,x2,y2 mm crease crosses a 0-based square interior edge to edge.",
                "Test horizontal or vertical crease reach on a square given its side length in mm.",
            ),
            (P(("line", "endpoints_mm")), P(("side", "paper_side_mm"))),
        ),
    ),
    tasks=(
        Task(
            "convert_without_draft",
            (
                (
                    User(
                        (
                            "On a {side} mm square, the current frame maps into the original at {turn}° CCW about the square center. Convert crease x1,y1,x2,y2={line} mm. No draft.",
                            "Map {line} (current endpoint coordinates in mm) to original using {turn}° CCW about the center of the {side} mm square.",
                            "I just need original endpoints: current x1,y1,x2,y2={line} mm, square {side} mm, current-to-original rotation {turn}° CCW about center.",
                        )
                    ),
                    Call("map_crease", line="{line}", side="{side}", turn="{turn}"),
                    Assistant(("Original x1,y1,x2,y2: {result.original} mm.",)),
                ),
            ),
            CASES,
        ),
        Task(
            "draft_already_original",
            (
                (
                    User(
                        (
                            "Draft a {style} fold for {book}; x1,y1,x2,y2={line} mm is already in original coordinates.",
                            "Write an unsaved {style} step for {book} along original-frame endpoints {line} mm.",
                            "For {book}, put a {style} fold along {line} (original x1,y1,x2,y2 in mm) into a draft. Do not rotate the coordinates.",
                        )
                    ),
                    Call("draft", book="{book}", line="{line}", style="{style}"),
                    DRAFT_REPLY,
                ),
            ),
            CASES,
        ),
        Task(
            "draft_after_saved_orientation",
            (
                (
                    DRAFT_FROM_LOG,
                    STATE,
                    Call(
                        "map_crease",
                        save_as="mapped",
                        line="{line}",
                        side="{state.side}",
                        turn="{state.turn}",
                    ),
                    Call(
                        "draft",
                        book="{book}",
                        line="{mapped.original}",
                        style="{style}",
                    ),
                    DRAFT_REPLY,
                ),
            ),
            cases_with_state("recorded"),
        ),
        Task(
            "hold_draft_without_saved_orientation",
            (
                (
                    DRAFT_FROM_LOG,
                    STATE,
                    Assistant(
                        (
                            "I didn't draft the fold: {state.detail} What's the current-to-original CCW turn and square side after step {step}?",
                        )
                    ),
                ),
            ),
            cases_with_state("missing"),
        ),
        Task(
            "review_logged_fold",
            (
                (
                    User(
                        (
                            "What's the original crease line and fold type at step {step} of {book}?",
                            "Read the crease instruction entered for {book}, step {step}; don't draft a new one.",
                            "Which endpoints and valley-or-mountain instruction are already in {book} at step {step}?",
                        )
                    ),
                    Call("read_crease", book="{book}", step="{step}"),
                    Assistant(
                        (
                            "Step {step} records a {result.style} fold at {result.line}, in original x1,y1,x2,y2 mm.",
                        )
                    ),
                ),
            ),
            CASES,
        ),
        Task(
            "inspect_crease_reach",
            (
                (
                    User(
                        (
                            "Does crease {test_line} (x1,y1,x2,y2 mm) run between opposite edges of my {side} mm square, using a corner at 0,0?",
                            "Check whether {test_line} mm makes a full straight crease through the interior of a {side} mm square in a zero-origin frame.",
                            "On a 0-based {side} mm square, will endpoints {test_line} (x1,y1,x2,y2 in mm) reach both opposite edges? Just check the geometry.",
                        )
                    ),
                    Call("crease_span", line="{test_line}", side="{side}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            CASES,
        ),
    ),
)

SIMULATIONS = {
    "previous_state": (direct_case, previous_state),
    "map_crease": (direct_case, map_crease),
    "draft": (direct_case, draft),
    "read_crease": (direct_case, read_crease),
    "crease_span": (direct_case, crease_span),
}
