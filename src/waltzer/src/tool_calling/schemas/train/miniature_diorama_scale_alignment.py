"""Translate scale drawings and check dry-fit footprints on a model base."""

from fractions import Fraction
from functools import partial
from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


SCALES = (12, 24, 35, 48, 72, 87, 100, 144)


def scale_notes(drawing):
    a, b, c = blake2s(drawing.encode(), digest_size=3).digest()
    title = a % len(SCALES)
    sticker = title
    if b % 2:
        sticker = (title + 1 + b // 2 % (len(SCALES) - 1)) % len(SCALES)
    factor = 1 + c % 3
    return {
        "title": f"1:{SCALES[title]}",
        "sticker": f"{factor}:{factor * SCALES[sticker]}",
    }


def ratio(scale):
    drawing, full_size = map(int, scale.split(":"))
    return Fraction(full_size, drawing)


def translate(rect, sketch_scale, model_scale, anchor):
    x, y, width, depth = map(Fraction, rect.split(","))
    ox, oy = map(Fraction, anchor.split(","))
    factor = ratio(sketch_scale) / ratio(model_scale)
    mapped = (ox + x * factor, oy + y * factor, width * factor, depth * factor)
    return {"model_rect": ",".join(map(str, mapped))}


def compare(title, sticker):
    scale = ratio(title)
    if scale != ratio(sticker):
        return {
            "finding": "The two scales conflict; neither is selected by this comparison."
        }
    return {
        "finding": "The two scales are equivalent.",
        "shared_scale": f"{scale.denominator}:{scale.numerator}",
    }


def fit(rect, board):
    x, y, width, depth = map(Fraction, rect.split(","))
    limit_x, limit_y = map(Fraction, board.split(","))
    overhang = [
        edge
        for edge, excess in (
            ("left", -x),
            ("bottom", -y),
            ("right", x + width - limit_x),
            ("top", y + depth - limit_y),
        )
        if excess > 0
    ]
    return {
        "finding": (
            f"It overhangs: {', '.join(overhang)}."
            if overhang
            else "It fits on the base in that position, with no overhang."
        )
    }


def board_size(base):
    a, b = blake2s(base.encode(), digest_size=2).digest()
    return {"usable_mm": f"{90 + a % 90},{80 + b % 90}"}


def cases(rng, count):
    for _ in range(count):
        x, y = rng.randrange(-8, 41), rng.randrange(-5, 37)
        w, d = rng.randrange(12, 85), rng.randrange(9, 73)
        bx, by = rng.randrange(40, 142), rng.randrange(36, 124)
        first = rng.choice(SCALES)
        factor = rng.choice((1, 2, 3))
        second = rng.choice((first, rng.choice(SCALES)))
        theme = rng.choice(
            ("Bakery", "Canal", "Depot", "Ferry", "Foundry", "Greenhouse", "Plaza")
        )
        title = f"{theme} {rng.choice(('Arcade', 'Corner', 'Entrance', 'Kiosk', 'Pavilion', 'Shed'))}"
        title += f" (sheet {rng.randrange(100000, 1000000)})"
        yield {
            "drawing": title,
            "base": f"{theme} {rng.choice(('Bay', 'Display', 'Inset', 'Tray'))}",
            "rect": f"{x},{y},{w},{d}",
            "board": f"{bx},{by}",
            "anchor": f"{rng.randrange(10, 52)},{rng.randrange(10, 43)}",
            "sketch_scale": f"1:{first}",
            "model_scale": f"1:{rng.choice(SCALES)}",
            "printed": f"1:{first}",
            "pencilled": f"{factor}:{factor * second}",
        }


def _named_cases(rng, count, *, agree):
    remaining = count
    while remaining > 0:
        for case in cases(rng, remaining):
            notes = scale_notes(case["drawing"])
            if (ratio(notes["title"]) == ratio(notes["sticker"])) == agree:
                yield case
                remaining -= 1


PLACE = User(
    (
        "Place {drawing} in my {model_scale} base plan using the sketch's recorded scale. Its rectangle is {rect} (sketch x,y,w,d in mm), with parallel axes and the sketch origin at {anchor} model mm.",
        "Use the recorded scale on {drawing} to put its {rect} mm sketch footprint (x,y,w,d) on the {model_scale} plan. The axes line up and sketch (0,0) lands at {anchor} mm on the plan.",
        "Can you commit the placement of {drawing} in my {model_scale} plan? Use the scale on the drawing. Sketch x,y,w,d are {rect} mm; the axes match and the sketch origin is at {anchor} model mm.",
    )
)
NOTES = Call("scale_notes", save_as="notes", drawing="{drawing}")
COMPARE_NOTES = Call(
    "compare", save_as="agreement", title="{notes.title}", sticker="{notes.sticker}"
)

SCHEMA = Schema(
    id="miniature_diorama_scale_alignment",
    offer_all_tools=True,
    tools=(
        Tool(
            "scale_notes",
            ("read_sketch_labels", "get_drawing_scale_notes"),
            (
                "Read the title-block and sticker scales recorded for a sketch.",
                "Pull the two scale markings for a named drawing without choosing between them.",
            ),
            (P(("drawing", "sketch_name")),),
        ),
        Tool(
            "translate",
            ("project_sketch_footprint", "convert_model_rectangle"),
            (
                "Scale sketch x,y,width,depth in mm into model mm and offset by model anchor x,y.",
                "Map an axis-aligned sketch rectangle in mm from sketch ratio to model ratio at an anchor.",
            ),
            (
                P(("rect", "sketch_xy_size_mm")),
                P(("sketch_scale", "source_ratio")),
                P(("model_scale", "target_ratio")),
                P(("anchor", "sketch_origin_on_model_mm")),
            ),
        ),
        Tool(
            "compare",
            ("compare_scale_markings", "check_scale_agreement"),
            (
                "Test whether two written scale ratios are equivalent and return their shared ratio if so.",
                "Compare title and sticker ratios. Return the common scale when they agree; do not choose when they conflict.",
            ),
            (P(("title", "title_ratio")), P(("sticker", "sticker_ratio"))),
        ),
        Tool(
            "fit",
            ("check_base_fit", "test_model_overhang"),
            (
                "Check model x,y,width,depth in mm against a base width,depth starting at 0,0.",
                "Report any edge overhang from a placed model rectangle and usable base size in mm.",
            ),
            (P(("rect", "model_xy_size_mm")), P(("board", "base_size_mm"))),
        ),
        Tool(
            "board_size",
            ("read_usable_base", "find_display_dimensions"),
            (
                "Look up the usable width and depth of a named display base.",
                "Read the clear base dimensions in mm; does not judge a footprint.",
            ),
            (P(("base", "display_name")),),
        ),
    ),
    tasks=(
        Task(
            "map_with_explicit_scale",
            (
                (
                    User(
                        (
                            "Sketch rectangle {rect} is x,y,width,depth in mm at {sketch_scale}. Model is {model_scale}, with sketch origin at model {anchor} mm and parallel axes. Give the model rectangle.",
                            "Convert {rect} (sketch mm: x,y,w,d) from {sketch_scale} into a {model_scale} model; axes match and the model anchor for (0,0) is {anchor} mm.",
                            "I need model x,y,w,d in mm for sketch {rect} mm. Use sketch scale {sketch_scale}, model scale {model_scale}, no rotation, and origin offset {anchor} mm.",
                        )
                    ),
                    Call(
                        "translate",
                        rect="{rect}",
                        sketch_scale="{sketch_scale}",
                        model_scale="{model_scale}",
                        anchor="{anchor}",
                    ),
                    Assistant(("Model x,y,width,depth in mm: {result.model_rect}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "compare_printed_and_pencilled",
            (
                (
                    User(
                        (
                            "The title block says {printed} and the sticker says {pencilled}. Are those actually the same scale?",
                            "Do the title ratio {printed} and sticker ratio {pencilled} agree after simplification?",
                            "Check whether the two scale markings, title {printed} and sticker {pencilled}, conflict.",
                        )
                    ),
                    Call("compare", title="{printed}", sticker="{pencilled}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            cases,
        ),
        Task(
            "check_positioned_footprint",
            (
                (
                    User(
                        (
                            "Will the model footprint {rect} fit on a {board} base? Both are mm; footprint x,y,w,d, base origin 0,0 and size w,d.",
                            "Test overhang, no rotation: placed model x,y,w,d={rect} mm on a zero-origin base w,d={board} mm.",
                            "My rectangle is already in model mm, x,y,width,depth={rect}. Base starts at 0,0 and measures {board} mm (w,d). Does it fit as placed?",
                        )
                    ),
                    Call("fit", rect="{rect}", board="{board}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            cases,
        ),
        Task(
            "measure_named_base_then_fit",
            (
                (
                    User(
                        (
                            "Look up the usable size of {base}. Will footprint {rect} (model x,y,w,d mm) fit from that base's 0,0 origin as positioned?",
                            "Does my installed position {rect} in model x,y,w,d mm overhang the usable area of {base}? The base lower-left is 0,0.",
                            "Use the saved clear dimensions for {base} to check x,y,w,d={rect} model mm against its zero-origin base.",
                        )
                    ),
                    Call("board_size", save_as="base_spec", base="{base}"),
                    Call("fit", rect="{rect}", board="{base_spec.usable_mm}"),
                    Assistant(
                        (
                            "Usable width,depth: {base_spec.usable_mm} mm. {result.finding}",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "apply_confirmed_title_scale",
            (
                (
                    User(
                        (
                            "For {drawing}, the title-block scale is the one I want. Map sketch x,y,w,d {rect} mm onto a {model_scale} model with parallel axes and origin at {anchor} mm.",
                            "Read the title marking on {drawing} and use it, not the sticker. Convert {rect} (sketch x,y,w,d mm) for model {model_scale} with aligned axes and model origin offset {anchor} mm.",
                            "The title block is authoritative for {drawing}. Give model x,y,w,d at {model_scale} for sketch {rect} mm, with no rotation and the sketch origin at {anchor} model mm.",
                        )
                    ),
                    NOTES,
                    Call(
                        "translate",
                        rect="{rect}",
                        sketch_scale="{notes.title}",
                        model_scale="{model_scale}",
                        anchor="{anchor}",
                    ),
                    Assistant(
                        (
                            "Using the title-block scale {notes.title}, model x,y,w,d is {result.model_rect} mm.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "hold_unconfirmed_placement",
            (
                (
                    PLACE,
                    NOTES,
                    COMPARE_NOTES,
                    Assistant(
                        (
                            "I didn't place it. The title block says {notes.title} while the sticker says {notes.sticker}. Which should govern the placement?",
                        )
                    ),
                ),
            ),
            partial(_named_cases, agree=False),
        ),
        Task(
            "project_agreeing_scale",
            (
                (
                    PLACE,
                    NOTES,
                    COMPARE_NOTES,
                    Call(
                        "translate",
                        rect="{rect}",
                        sketch_scale="{agreement.shared_scale}",
                        model_scale="{model_scale}",
                        anchor="{anchor}",
                    ),
                    Assistant(
                        (
                            "The scale labels agree at {agreement.shared_scale}. The projected rectangle is "
                            "{result.model_rect} mm (x,y,w,d). I haven't changed the plan.",
                        )
                    ),
                ),
            ),
            partial(_named_cases, agree=True),
        ),
    ),
)

SIMULATIONS = {
    "scale_notes": (direct_case, scale_notes),
    "translate": (direct_case, translate),
    "compare": (direct_case, compare),
    "fit": (direct_case, fit),
    "board_size": (direct_case, board_size),
}
