"""Translate metadata rectangles between rotated crop and source pixel frames."""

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


def _catalog():
    rng = Random(7943)
    placements, canvases = {}, {}
    crop_ids = rng.sample(range(1000, 9999), 640)
    source_ids = rng.sample(range(1000, 9999), 640)
    for crop_id, source_id in zip(crop_ids, source_ids):
        width, height = rng.randrange(74, 116), rng.randrange(66, 108)
        w, h = rng.randrange(25, 43), rng.randrange(23, 39)
        x = rng.choice(
            (
                rng.randrange(-9, 6),
                rng.randrange(15, 29),
                width - w + rng.randrange(-6, 10),
            )
        )
        y = rng.choice(
            (
                rng.randrange(-8, 7),
                rng.randrange(15, 26),
                height - h + rng.randrange(-6, 10),
            )
        )
        source = f"S{source_id}"
        placements[f"C{crop_id}"] = (source, x, y, w, h, rng.choice((0, 90, 180, 270)))
        canvases[source] = (0, 0, width, height)
    return placements, canvases


PLACEMENTS, CANVASES = _catalog()


def _placement(crop):
    source, x, y, w, h, cw = PLACEMENTS[crop]
    return {"source": source, "window": [x, y, x + w, y + h], "cw": cw}


def _canvas(source):
    return {"bounds": CANVASES[source]}


def _axes(crop):
    _, _, _, w, h, cw = PLACEMENTS[crop]
    return {
        "display_size": [h, w] if cw in (90, 270) else [w, h],
        "origin": "top left",
        "axes": "x right, y down",
        "edges": "half-open",
    }


def _intersect(a, b):
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return box if box[0] < box[2] and box[1] < box[3] else None


def _subtract(outer, inner):
    if inner is None:
        return [outer]
    l, t, r, b = outer
    x0, y0, x1, y1 = inner
    bands = ((l, t, r, y0), (l, y1, r, b), (l, y0, x0, y1), (x1, y0, r, y1))
    return [box for box in bands if box[0] < box[2] and box[1] < box[3]]


def _rotate_box(box, convert):
    x0, y0, x1, y1 = box
    p, q = convert(x0, y0), convert(x1, y1)
    return (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))


def _crop_to_source(u, v, x, y, w, h, cw):
    a, b = {0: (u, v), 90: (v, h - u), 180: (w - u, h - v), 270: (w - v, u)}[cw]
    return x + a, y + b


def _source_to_crop(a, b, x, y, w, h, cw):
    a, b = a - x, b - y
    return {0: (a, b), 90: (h - b, a), 180: (w - a, h - b), 270: (b, w - a)}[cw]


def _transfer(crop, source, rect, *, forward):
    linked, *transform = PLACEMENTS[crop]
    if source != linked:
        return {"error": "source does not match crop placement"}
    entered = tuple(map(int, rect.split(",")))
    window = tuple(_placement(crop)["window"])
    shared = _intersect(window, CANVASES[source])

    def to_crop(box):
        return _rotate_box(box, lambda a, b: _source_to_crop(a, b, *transform))

    def to_source(box):
        return _rotate_box(box, lambda u, v: _crop_to_source(u, v, *transform))

    projected = (to_source if forward else to_crop)(entered)
    kept_source = (
        _intersect(projected if forward else entered, shared) if shared else None
    )
    kept_crop = to_crop(kept_source) if kept_source else None
    return {
        "projected": projected,
        "crop": kept_crop,
        "source": kept_source,
        "unmapped": _subtract(entered, kept_crop if forward else kept_source),
    }


def _forward(crop, source, rect):
    return _transfer(crop, source, rect, forward=True)


def _reverse(crop, source, rect):
    return _transfer(crop, source, rect, forward=False)


def _rect(rng, box):
    x0, y0, x1, y1 = box
    x = rng.choice(
        (x0 - rng.randrange(2, 11), x0 + rng.randrange(3, 8), x1 - rng.randrange(-4, 6))
    )
    y = rng.choice(
        (y0 - rng.randrange(2, 11), y0 + rng.randrange(3, 8), y1 - rng.randrange(-4, 6))
    )
    return ",".join(
        map(str, (x, y, x + rng.randrange(5, 15), y + rng.randrange(4, 15)))
    )


def _cases(rng, count):
    for crop in rng.sample(tuple(PLACEMENTS), count):
        source, x, y, w, h, cw = PLACEMENTS[crop]
        dw, dh = (h, w) if cw in (90, 270) else (w, h)
        yield {
            "crop": crop,
            "source": source,
            "local_rect": _rect(rng, (0, 0, dw, dh)),
            "source_rect": _rect(rng, (x, y, x + w, y + h)),
        }


CROP = Parameter(("crop", "cutout"))
SOURCE = Parameter(("source", "master"))
RECT = Parameter(("rect", "xyxy"))
PLACEMENT = Call("placement", crop="{crop}", save_as="placement")

SCHEMA = Schema(
    "miniature_box_art_crop_coordinate_transform",
    (
        Tool(
            "placement",
            ("read_crop_placement", "get_mount_geometry"),
            (
                "Get the linked source, unrotated window and clockwise turn.",
                "Read where a crop sits before display rotation.",
            ),
            (CROP,),
        ),
        Tool(
            "forward",
            ("crop_rect_to_source", "project_crop_bounds"),
            (
                "Map display xyxy to source pixels and clip to both frames.",
                "Convert a crop-local rectangle; report unmapped input.",
            ),
            (CROP, SOURCE, RECT),
        ),
        Tool(
            "reverse",
            ("source_rect_to_crop", "project_master_bounds"),
            (
                "Map source xyxy into crop display pixels and clip.",
                "Convert a master rectangle; report unmapped input.",
            ),
            (CROP, SOURCE, RECT),
        ),
        Tool(
            "canvas",
            ("read_source_canvas", "master_pixel_bounds"),
            (
                "Read scanned source bounds, independent of placement.",
                "Get the source's actual pixel extent.",
            ),
            (SOURCE,),
        ),
        Tool(
            "axes",
            ("read_crop_axes", "display_frame_spec"),
            (
                "Read crop-display dimensions and coordinate conventions.",
                "Get displayed size, origin, axes and edge rules.",
            ),
            (CROP,),
        ),
    ),
    (
        Task(
            "display_to_source",
            (
                (
                    User(
                        (
                            "Map crop-display rectangle ({local_rect}) on {crop} to its linked source. Report clipping in crop pixels.",
                            "Where does displayed xyxy {local_rect} for {crop} land on the master? Keep both mapped frames and lost crop pixels.",
                            "Transfer {crop}'s display box {local_rect} to source coordinates, accounting for the turn and any unmapped area.",
                        )
                    ),
                    PLACEMENT,
                    Call(
                        "forward",
                        crop="{crop}",
                        source="{placement.source}",
                        rect="{local_rect}",
                    ),
                    Assistant(
                        (
                            "Projected source: {result.projected}. Kept (crop → source): {result.crop} → {result.source}. "
                            "Unmapped crop boxes: {result.unmapped}. None means no kept rectangle.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "source_to_display",
            (
                (
                    User(
                        (
                            "Map source rectangle ({source_rect}) into rotated crop {crop}; list any source pixels it misses.",
                            "For the master linked to {crop}, transfer xyxy {source_rect} into the crop display and give both clipped boxes.",
                            "I marked {source_rect} in source pixels. Where is that on {crop}, and which source pieces don't map?",
                        )
                    ),
                    PLACEMENT,
                    Call(
                        "reverse",
                        crop="{crop}",
                        source="{placement.source}",
                        rect="{source_rect}",
                    ),
                    Assistant(
                        (
                            "Projected display: {result.projected}. Kept (source → crop): {result.source} → {result.crop}. "
                            "Unmapped source boxes: {result.unmapped}. None means no kept rectangle.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "placement_only",
            (
                (
                    User(
                        (
                            "Which source and unrotated window does {crop} use, and how far is it turned?",
                            "Pull the placement record for {crop}; I don't need rectangle transfer.",
                            "Give the master key, pre-rotation cut window and display turn for {crop}.",
                        )
                    ),
                    PLACEMENT,
                    Assistant(
                        (
                            "Source {placement.source}, window {placement.window}, {placement.cw}° clockwise.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "canvas_only",
            (
                (
                    User(
                        (
                            "What xyxy bounds actually exist on master scan {source}?",
                            "Get the full source pixel extent for {source}, not a crop window.",
                            "Read the independent canvas bounds of {source}. No coordinate transfer yet.",
                        )
                    ),
                    Call("canvas", source="{source}"),
                    Assistant(
                        ("The source bounds are {result.bounds}, end edges excluded.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unknown_frame",
            (
                (
                    User(
                        (
                            "I'm not sure which frame my numbers use for {crop}. Just read the display conventions for now.",
                            "Hold the transfer until I know the frame. How is the {crop} display measured?",
                            "Before I label my rectangle for {crop}, tell me display size, origin and axes; don't map anything.",
                        )
                    ),
                    Call("axes", crop="{crop}"),
                    Assistant(
                        (
                            "Display {result.display_size}, origin {result.origin}, {result.axes}; edges are {result.edges}. No transfer made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "placement": (direct_case, _placement),
    "forward": (direct_case, _forward),
    "reverse": (direct_case, _reverse),
    "canvas": (direct_case, _canvas),
    "axes": (direct_case, _axes),
}
