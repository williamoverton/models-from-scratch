"""Reconcile recorded offsets in a single fictional wall frame."""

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


def _record(span, interval, origin):
    if interval is None:
        return origin, None
    lo, hi = interval
    return origin, (lo, hi) if origin == "left" else (span - hi, span - lo)


def _left(span, record):
    origin, offsets = record
    return _record(span, offsets, origin)[1]


def _text(interval):
    return "unknown" if interval is None else f"{interval[0]}..{interval[1]}"


def _records():
    rng = Random(441709)
    edges = ("left", "right")
    for frame in rng.sample(range(1000, 9900), 384):
        span = rng.randint(24, 52)
        start = rng.randint(2, 9)
        end = start + rng.randint(3, 9)
        a = (start, end)
        b_start = end + rng.choice((-3, -2, 0, 1, 4))
        b = (b_start, b_start + rng.randint(1, 6))
        copy_start = start + rng.choice((0, 0, 0, -1, 1))
        copy = (copy_start, end)
        yield (
            str(frame),
            (
                span,
                _record(span, None if rng.randrange(7) == 0 else a, rng.choice(edges)),
                _record(span, None if rng.randrange(7) == 0 else b, rng.choice(edges)),
                _record(
                    span, None if rng.randrange(9) == 0 else copy, rng.choice(edges)
                ),
            ),
        )


RECORDS = dict(_records())


def source(frame):
    _, a, b, _ = RECORDS[frame]
    return {"a": f"{a[0]}: {_text(a[1])}", "b": f"{b[0]}: {_text(b[1])}"}


def frame_info(frame):
    return {"span": RECORDS[frame][0], "origin": "left", "unit": "grid ticks"}


def normalize(frame):
    span, a, b, _ = RECORDS[frame]
    return {"a": _text(_left(span, a)), "b": _text(_left(span, b))}


def relation(frame):
    span, a, b, _ = RECORDS[frame]
    a, b = _left(span, a), _left(span, b)
    if a is None or b is None:
        return {"relation": "unknown: missing interval"}
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    if hi < lo:
        return {"relation": f"separate by {lo - hi} ticks"}
    if hi == lo:
        return {"relation": f"contact only at {lo}; zero shared length"}
    return {"relation": f"overlap at {lo}..{hi}; {hi - lo} shared ticks"}


def witness(frame, left_a):
    span, _, _, copied_a = RECORDS[frame]
    copy = _text(_left(span, copied_a))
    if "unknown" in (copy, left_a):
        finding = "inconclusive"
    else:
        finding = "match" if copy == left_a else "mismatch"
    return {"witness_a": copy, "finding": finding}


def cases(rng, count):
    for frame in rng.choices(tuple(RECORDS), k=count):
        yield {"frame": frame}


FRAME = Parameter(("frame", "wall_ref"))
SCHEMA = Schema(
    id="campus_poster_corridor_mirrored_wall_coordinates",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_offsets", "original_wall_entries"),
            (
                "Read both entries as filed from their own edges.",
                "Fetch raw offsets with their stated origins.",
            ),
            (FRAME,),
        ),
        Tool(
            "frame_info",
            ("read_frame", "wall_grid_spec"),
            (
                "Read the frame span, common origin and unit.",
                "Get grid metadata without reading intervals.",
            ),
            (FRAME,),
        ),
        Tool(
            "normalize",
            ("left_coordinates", "align_wall_offsets"),
            (
                "Convert both entries to the left-origin frame.",
                "Express filed intervals from the left edge; keep unknowns.",
            ),
            (FRAME,),
        ),
        Tool(
            "relation",
            ("compare_wall_intervals", "wall_contact"),
            (
                "Classify contact, overlap, gap or missing bounds.",
                "Measure shared length or gap after origin conversion.",
            ),
            (FRAME,),
        ),
        Tool(
            "witness",
            ("check_witness_a", "audit_left_entry_a"),
            (
                "Compare normalized A to an independent entry.",
                "Check primary A against the witness record in left coordinates.",
            ),
            (FRAME, Parameter(("left_a", "normalized_a"))),
        ),
    ),
    tasks=(
        Task(
            "normalize",
            (
                (
                    User(
                        (
                            "On frame {frame}, express entries A and B from the left edge regardless of how they were filed.",
                            "Convert both intervals on {frame} to left-origin offsets. Don't fill in missing values.",
                            "I need A and B in the same left-based coordinate frame for wall {frame}.",
                        )
                    ),
                    Call("normalize", frame="{frame}"),
                    Assistant(("Left-origin offsets: A {result.a}; B {result.b}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "contact_or_overlap",
            (
                (
                    User(
                        (
                            "Do A and B on frame {frame} overlap, just touch, or have a gap?",
                            "Check for shared length between the two entries on {frame}, allowing for opposite origins.",
                            "What's the relationship of A to B on {frame}? Endpoint-only contact doesn't count as overlap.",
                        )
                    ),
                    Call("relation", frame="{frame}"),
                    Assistant(("In left coordinates: {result.relation}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "verify_primary",
            (
                (
                    User(
                        (
                            "For {frame}, compare A in left coordinates with the witness's independently filed A.",
                            "Check the primary A on {frame} against the witness record in the same orientation.",
                            "Does the independent record agree with A on {frame} after converting both to left offsets?",
                        )
                    ),
                    Call("normalize", save_as="left", frame="{frame}"),
                    Call("witness", frame="{frame}", left_a="{left.a}"),
                    Assistant(
                        (
                            "{result.finding}: primary A {left.a}; witness A {result.witness_a} (left origin).",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "originals_only",
            (
                (
                    User(
                        (
                            "Show the entries for {frame} exactly as filed. Don't make corrections without approval.",
                            "Read both original offsets and edge labels on {frame}. The correction ticket isn't approved.",
                            "For now, pull the raw interval records on {frame}; no rewriting while the reference edge is under review.",
                        )
                    ),
                    Call("source", frame="{frame}"),
                    Assistant(
                        ("Original A ({result.a}); original B ({result.b}). No edits.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "frame_not_entries",
            (
                (
                    User(
                        (
                            "How long is frame {frame} in the records, and what origin and unit does that frame use?",
                            "Read the coordinate specification for {frame}. I'm asking about the whole frame, not A or B.",
                            "Give me the frame span, origin and unit for {frame}; no interval conversion needed.",
                        )
                    ),
                    Call("frame_info", frame="{frame}"),
                    Assistant(
                        (
                            "Frame span: {result.span} {result.unit}, measured from the {result.origin} edge.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "source": (direct_case, source),
    "frame_info": (direct_case, frame_info),
    "normalize": (direct_case, normalize),
    "relation": (direct_case, relation),
    "witness": (direct_case, witness),
}
