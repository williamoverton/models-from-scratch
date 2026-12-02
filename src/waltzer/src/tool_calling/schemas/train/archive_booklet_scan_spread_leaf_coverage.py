"""Audit physical page zones without counting a gutter strip or duplicate twice."""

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


def _records():
    rng = random.Random(7342)
    for booklet, run in zip(
        rng.sample(range(1000, 9900), 700), rng.sample(range(1000, 9900), 700)
    ):
        left = rng.choice(("front", "2v", "4v", "8v"))
        right = rng.choice(("fly", "3r", "5r", "9r"))
        pages = (left, right)
        spread, single, strip, duplicate = rng.sample(range(100, 999), 4)
        zones = tuple(f"{page}:{zone}" for page in pages for zone in ("body", "fold"))
        left_body, left_fold, right_body, right_fold = zones
        frames = {
            spread: tuple(
                zone
                for zone in (left_body, left_fold, right_body)
                if rng.randrange(5) != 0
            ),
            single: tuple(
                zone for zone in (right_body, right_fold) if rng.getrandbits(1)
            ),
            strip: tuple(
                zone for zone in (left_fold, right_fold) if rng.randrange(4) == 0
            ),
        }
        source = rng.choice((spread, single))
        frames[duplicate] = frames[source]
        # The operator's entry is separate from the image observations.
        claim = rng.choice(("complete", "incomplete"))
        yield f"B{booklet}", (f"R{run}", zones, claim, frames, strip, duplicate, source)


_BOOKLETS = dict(_records())
_RUNS = {entry[0]: entry for entry in _BOOKLETS.values()}


def _layout(booklet):
    run, zones, claim, *_ = _BOOKLETS[booklet]
    return {"run": run, "required": ", ".join(zones), "operator": claim}


def _audit(run, required, claim):
    _, _, _, frames, *_ = _RUNS[run]
    pixels = {zone for hits in frames.values() for zone in hits}
    missing = [zone for zone in required.split(", ") if zone not in pixels]
    actual = "incomplete" if missing else "complete"
    return {
        "pixels": actual,
        "missing": ", ".join(missing) or "none",
        "comparison": "agrees" if actual == claim else "disagrees",
    }


def _frames(run):
    _, _, _, frames, strip, duplicate, _ = _RUNS[run]
    spread, single = tuple(frames)[:2]
    return {
        "frames": "; ".join(
            f"{frame} ({kind}): {', '.join(frames[frame]) or 'no page zones'}"
            for frame, kind in (
                (spread, "spread"),
                (single, "single"),
                (strip, "gutter"),
                (duplicate, "duplicate"),
            )
        )
    }


def _gutter(run):
    _, _, _, frames, strip, _, _ = _RUNS[run]
    visible = frames[strip]
    finding = (
        f"page fold zones visible: {', '.join(visible)}"
        if visible
        else "gutter only; no page zone is visible"
    )
    return {"frame": str(strip), "finding": finding}


def _duplicate(run):
    *_, duplicate, source = _RUNS[run]
    return {"frame": str(duplicate), "source": str(source)}


def _cases(rng, count):
    return (
        {"booklet": booklet, "run": _BOOKLETS[booklet][0]}
        for booklet in rng.sample(tuple(_BOOKLETS), count)
    )


BOOKLET = Parameter(("booklet", "volume"))
RUN = Parameter(("run", "capture_run"))
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("layout", _layout),
        ("audit", _audit),
        ("frames", _frames),
        ("gutter", _gutter),
        ("duplicate", _duplicate),
    )
}

SCHEMA = Schema(
    "archive_booklet_scan_spread_leaf_coverage",
    (
        Tool(
            "layout",
            ("read_leaf_register", "get_zone_plan"),
            (
                "Get required page zones and operator entry.",
                "Read the booklet layout and logged coverage claim.",
            ),
            (BOOKLET,),
        ),
        Tool(
            "audit",
            ("audit_zone_union", "check_capture_zones"),
            (
                "Compare pixel coverage with required zones and claim.",
                "Check the claimed coverage against visible page zones.",
            ),
            (
                RUN,
                Parameter(("required", "required_zones")),
                Parameter(("claim", "operator_entry")),
            ),
        ),
        Tool(
            "frames",
            ("list_scan_frames", "read_frame_zones"),
            ("List frame types and visible zones.", "Show what each frame captures."),
            (RUN,),
        ),
        Tool(
            "gutter",
            ("read_gutter_review", "inspect_center_strip"),
            (
                "Read the gutter review for a run.",
                "Find whether the gutter strip shows page zones.",
            ),
            (RUN,),
        ),
        Tool(
            "duplicate",
            ("read_frame_duplicate", "find_repeated_frame"),
            (
                "Find the duplicate and its source frame.",
                "Get the matching original and duplicate frame numbers.",
            ),
            (RUN,),
        ),
    ),
    (
        Task(
            "verify_entry",
            (
                (
                    User(
                        (
                            "Does the logged coverage for {booklet} match the scans? Name any missing zones.",
                            "Audit {booklet}'s operator entry against the images and list uncovered regions.",
                            "Check the scan coverage claim for {booklet}. Which required zones, if any, are missing?",
                        )
                    ),
                    Call("layout", booklet="{booklet}", save_as="plan"),
                    Call(
                        "audit",
                        run="{plan.run}",
                        required="{plan.required}",
                        claim="{plan.operator}",
                    ),
                    Assistant(
                        (
                            "The register says {plan.operator}. Pixel coverage is {result.pixels} and {result.comparison} with the entry. Missing: {result.missing}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory_frames",
            (
                (
                    User(
                        (
                            "List the type and visible page zones of each frame in {run}.",
                            "What does each frame in {run} actually show? Include the strip and repeat.",
                            "Give me the frame-by-frame image inventory for {run}, not just the overall status.",
                        )
                    ),
                    Call("frames", run="{run}"),
                    Assistant(("{result.frames}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "assess_strip",
            (
                (
                    User(
                        (
                            "Does the gutter frame in {run} show an inner page zone?",
                            "Is the center strip in {run} usable as evidence of a page fold?",
                            "Tell me whether {run}'s reviewed gutter shot contains actual page coverage.",
                        )
                    ),
                    Call("gutter", run="{run}"),
                    Assistant(("Frame {result.frame}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "identify_repeat",
            (
                (
                    User(
                        (
                            "Find the duplicate and its source in {run}; keep both files.",
                            "Which frame in {run} is a repeat, and which one does it copy?",
                            "Give me the frame pair the duplicate finder matched in {run}. No deletion.",
                        )
                    ),
                    Call("duplicate", run="{run}"),
                    Assistant(
                        (
                            "Frame {result.frame} duplicates {result.source}; it adds no coverage. Neither file was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "triage_unclear_correction",
            (
                (
                    User(
                        (
                            "They said to change something on {booklet}'s register. Pull the current entry for me first.",
                            "Someone wants a correction on {booklet}, but didn't say which field. Show me what's on file.",
                            "I have a vague note to fix {booklet}. What does its current coverage record say?",
                        )
                    ),
                    Call("layout", booklet="{booklet}"),
                    Assistant(
                        (
                            "The entry says {result.operator} for {result.run}, covering required zones {result.required}. No change made; the correction hasn't been specified.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
