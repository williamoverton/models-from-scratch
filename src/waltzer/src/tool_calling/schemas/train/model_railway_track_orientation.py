"""Plan joints on a miniature railway board without moving any track."""

from fractions import Fraction
from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


def transform(pose, endpoint):
    x, y, angle = map(int, pose.split(","))
    u, v, heading = map(int, endpoint.split(","))
    offsets = ((u, v), (-v, u), (-u, -v), (v, -u))
    dx, dy = offsets[(angle % 360) // 90]
    return {"tip": f"{x + dx},{y + dy},{(heading + angle) % 360}"}


def coupling(first, second):
    x, y, a = map(int, first.split(","))
    u, v, b = map(int, second.split(","))
    gap = abs(x - u) + abs(y - v)
    facing = (a - b) % 360 == 180
    if gap:
        verdict = "The tips are at different positions."
    elif not facing:
        verdict = "The tips meet, but their outward headings are not opposite."
    else:
        verdict = "The tips coincide and their outward headings oppose."
    return {
        "joint": "fits" if not gap and facing else "does not fit",
        "reason": verdict,
    }


def find(label, deck):
    if deck == "any":
        return {"upper": f"{label} / upper deck", "lower": f"{label} / lower deck"}
    key = blake2s(f"{label}:{deck}".encode(), digest_size=5).hexdigest()
    return {"reference": f"TRK-{key}"}


def pose_sheet(segment):
    a, b, c, d, e = blake2s(segment.encode(), digest_size=5).digest()
    return {
        "pose": f"{a},{b},{c % 4 * 90}",
        "outer_tip": f"{20 + d % 70},0,{e % 4 * 90}",
    }


def gauge(first_mm, second_mm):
    return {
        "match": "same nominal gauge"
        if Fraction(first_mm) == Fraction(second_mm)
        else "different nominal gauges"
    }


def cases(rng, count):
    for _ in range(count):
        x, y = rng.randrange(25, 220), rng.randrange(25, 220)
        angle = rng.randrange(-8, 9) * 90
        tip, local = (rng.randrange(4) * 90 for _ in range(2))
        u, v = rng.randrange(8, 70), rng.randrange(-18, 19)
        gap, turn = rng.choice(((0, 180), (0, 0), (0, 90), (rng.randrange(1, 6), 180)))
        first_mm = rng.choice(("9", "12", "16.5", "19", "32"))
        second_mm = rng.choice((first_mm, "9", "12", "16.5", "19", "32"))
        label = f"{rng.choice(('Birch', 'Granite', 'Heron', 'Market', 'Quarry', 'Willow'))} {rng.choice(('Approach', 'Bend', 'Branch', 'Link', 'Spur', 'Throat'))}"
        yield {
            "label": label,
            "deck": rng.choice(("upper", "lower")),
            "pose": f"{x},{y},{angle}",
            "endpoint": f"{u},{v},{local}",
            "first": f"{x},{y},{tip}",
            "second": f"{x + gap},{y},{(tip + turn) % 360}",
            "first_mm": first_mm,
            "second_mm": second_mm,
        }


SCHEMA = Schema(
    id="model_railway_track_orientation",
    offer_all_tools=True,
    tools=(
        Tool(
            "transform",
            ("track_tip_on_board", "map_local_track_end"),
            (
                "Map a local tip x,y,heading through a board pose x,y,rotation in signed multiples of 90°.",
                "Convert track-end XY and outward angle to the board frame; positive quarter turns are CCW.",
            ),
            (P(("pose", "board_xy_rotation")), P(("endpoint", "local_xy_heading"))),
        ),
        Tool(
            "coupling",
            ("check_track_joint", "compare_board_tips"),
            (
                "Check two board-frame x,y,outward-heading tips for coincidence and opposition.",
                "Test a rigid joint between placed tips given as x,y,degrees in board coordinates.",
            ),
            (P(("first", "tip_a")), P(("second", "tip_b"))),
        ),
        Tool(
            "find",
            ("find_named_track", "list_segment_matches"),
            (
                "Find the exact track reference for a short label on the given deck; use 'any' to list matches.",
                "Resolve a segment label to its track ID on the upper or lower deck, or list matching deck labels with 'any'.",
            ),
            (P(("label", "segment_name")), P(("deck", "deck_filter"))),
        ),
        Tool(
            "pose_sheet",
            ("read_segment_pose", "inspect_track_placement"),
            (
                "Read the board pose and local outer tip for an exact track ID.",
                "Load placement and outer-tip coordinates for the track ID returned by a filtered lookup.",
            ),
            (P(("segment", "full_reference")),),
        ),
        Tool(
            "gauge",
            ("compare_track_gauges", "check_rail_spacing_match"),
            (
                "Compare two nominal track gauges in mm without checking their placement.",
                "Check rail spacing equality for two gauge values in millimeters.",
            ),
            (P(("first_mm", "gauge_a_mm")), P(("second_mm", "gauge_b_mm"))),
        ),
    ),
    tasks=(
        Task(
            "project_explicit_tip",
            (
                (
                    User(
                        (
                            "Pose {pose} (board x,y,CCW rotation); tip {endpoint} (local x,y,outward degrees). Give the board tip, including heading.",
                            "Map tip {endpoint} from local x,y,heading to board coordinates using x,y,CCW orientation {pose}.",
                            "For placement {pose} (x,y,CCW deg), what's the board x,y,heading of local end {endpoint}?",
                        )
                    ),
                    Call("transform", pose="{pose}", endpoint="{endpoint}"),
                    Assistant(("Board x,y,outward heading: {result.tip}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "test_placed_joint",
            (
                (
                    User(
                        (
                            "Tips {first} and {second} are board x,y,outward degrees. Will they couple directly?",
                            "Do the already placed ends {first} and {second} make a rigid joint? Tuples are board x,y,heading out.",
                            "Check alignment only: board tips {first} and {second}, in x,y,outward angle.",
                        )
                    ),
                    Call("coupling", first="{first}", second="{second}"),
                    Assistant(("The joint {result.joint}. {result.reason}",)),
                ),
            ),
            cases,
        ),
        Task(
            "resolve_deck_then_project",
            (
                (
                    User(
                        (
                            "What's the board x,y,outward angle of the outer tip of {label} on the {deck} deck? Look up its placement first.",
                            "Use the saved placement for {label} on the {deck} deck to give me the outer end in board coordinates and degrees.",
                            "Find the {deck} deck instance of {label} and convert its outer tip to the board frame.",
                        )
                    ),
                    Call("find", save_as="matches", label="{label}", deck="{deck}"),
                    Call(
                        "pose_sheet", save_as="placement", segment="{matches.reference}"
                    ),
                    Call(
                        "transform",
                        pose="{placement.pose}",
                        endpoint="{placement.outer_tip}",
                    ),
                    Assistant(
                        (
                            "On the {deck} deck, the outer tip's board x,y,heading is {result.tip}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "hold_ambiguous_move",
            (
                (
                    User(
                        (
                            "Move {label} one layout square east.",
                            "Shift the segment named {label} one square east.",
                            "Can you slide {label} one grid cell to the east?",
                        )
                    ),
                    Call("find", save_as="matches", label="{label}", deck="any"),
                    Assistant(
                        (
                            "I didn't move any track. I found {matches.upper} and {matches.lower}. Which one did you mean?",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "compare_rail_spacing",
            (
                (
                    User(
                        (
                            "Before lining up the tips, are {first_mm} mm and {second_mm} mm nominal gauges the same?",
                            "Is the rail spacing compatible between a {first_mm} mm piece and a {second_mm} mm piece? Ignore headings.",
                            "Compare {first_mm} mm against {second_mm} mm for gauge only; don't check or move the joint.",
                        )
                    ),
                    Call("gauge", first_mm="{first_mm}", second_mm="{second_mm}"),
                    Assistant(
                        (
                            "They have {result.match}; this doesn't establish joint alignment.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "transform": (direct_case, transform),
    "coupling": (direct_case, coupling),
    "find": (direct_case, find),
    "pose_sheet": (direct_case, pose_sheet),
    "gauge": (direct_case, gauge),
}
