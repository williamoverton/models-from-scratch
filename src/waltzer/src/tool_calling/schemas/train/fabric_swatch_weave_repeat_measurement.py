"""Measure a weave's repeat only from matched endpoints and calibrated scale."""

from fractions import Fraction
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


def _records():
    rng = Random(64523)
    rows = {}
    for code in rng.sample(range(0x10000, 0xFFFFF), 640):
        step = rng.randrange(16, 121)
        p0 = rng.randrange(4, 55)
        mode = rng.randrange(7)
        motif = rng.choice(("diamond tip", "cross center", "leaf notch", "bar join"))
        points = (p0, p0 + step, p0 + 2 * step)
        scan_complete = True
        if mode in (1, 2):
            points = (p0,)
            runout = rng.randrange(4, step)
            scan_complete = mode == 1
        elif mode == 3:
            points = (p0, p0 + step, p0 + 2 * step + rng.choice((-3, 4, 7)))
        elif mode == 6:
            points = points[:2]
        if len(points) > 1:
            runout = rng.randrange(3, step)
        edge = points[-1] + runout
        tick0 = rng.randrange(25)
        px_per_mm = rng.choice((2, 3, 4, 5, 8))
        span = rng.choice((10, 15, 20))
        ruler = (tick0, tick0 + px_per_mm * span, span, mode not in (4, 5))
        if mode == 4:
            ruler = None
        tape = Fraction(step + rng.choice((0, 0, 0, -5, 7)), px_per_mm)
        if mode == 1 and rng.randrange(4) == 0:
            tape = Fraction(rng.randrange(1, runout), px_per_mm)
        if rng.randrange(6) == 0:
            tape = None
        rows[f"W{code:x}"] = (motif, points, edge, scan_complete, ruler, tape)
    return rows


_ROWS = _records()


def _endpoints(swatch):
    motif, points, edge, scan_complete, _, _ = _ROWS[swatch]
    coordinates = ", ".join(map(str, points))
    coverage = "edge checked" if scan_complete else "last segment obscured"
    return f"Consecutive {motif} matches on warp axis: {coordinates} px; crop ends at {edge} px ({coverage})."


def _ruler(swatch):
    ruler = _ROWS[swatch][4]
    if ruler is None:
        return "No ruler calibration recorded."
    left, right, mm, usable = ruler
    scope = "same plane and axis" if usable else "ruler off plane; not transferable"
    return f"Ruler {left} to {right} px = {mm} mm ({scope})."


def _measure(swatch):
    _, points, edge, complete, ruler, _ = _ROWS[swatch]
    gaps = [b - a for a, b in zip(points, points[1:])]
    evidence = _endpoints(swatch) + " " + _ruler(swatch)
    if ruler is None or not ruler[3]:
        claim, reason = "uncertain", "No usable physical scale."
    elif len(gaps) >= 2 and len(set(gaps)) == 1:
        claim, reason = "exact", f"All {len(gaps)} consecutive matched intervals agree."
    elif not gaps and complete and edge > points[-1]:
        claim, reason = "minimum", "A checked crop ends before the next match."
    else:
        if len(gaps) == 1:
            reason = "One matched interval is not enough to confirm an exact repeat."
        elif gaps:
            reason = "Consecutive matched intervals disagree."
        else:
            reason = "The obscured crop cannot establish a lower bound."
        claim = "uncertain"
    if claim != "uncertain":
        left, right, mm, _ = ruler
        distance = gaps[0] if claim == "exact" else edge - points[-1]
        claim = f"{claim} {Fraction(distance * mm, right - left)} mm"
    return {"claim": claim, "basis": f"{evidence} {reason}"}


def _bench(swatch):
    tape = _ROWS[swatch][5]
    return (
        f"Independent bench repeat: {tape} mm on the warp axis."
        if tape is not None
        else "No independent bench measurement."
    )


def _verify(swatch, claim):
    tape = _ROWS[swatch][5]
    observed = _bench(swatch)
    if tape is None:
        return observed
    if claim == "uncertain":
        return f"{observed} The image claim remains unresolved."
    kind, value, _ = claim.split()
    expected = Fraction(value)
    if kind == "exact":
        relation = "agrees with" if tape == expected else "disagrees with"
    else:
        relation = "satisfies" if tape >= expected else "falls below"
    return f"{observed} It {relation} the image claim ({claim})."


def _cases(rng, count):
    for swatch in rng.sample(tuple(_ROWS), count):
        yield {"swatch": swatch}


SWATCH = Parameter(("swatch", "image_ref"))
CLAIM = Parameter(("claim", "image_measurement"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("endpoints", _endpoints),
        ("ruler", _ruler),
        ("measure", _measure),
        ("bench", _bench),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "fabric_swatch_weave_repeat_measurement",
    (
        Tool(
            "endpoints",
            ("read_weave_matches", "inspect_crop_endpoints"),
            (
                "Read motif matches and crop coverage.",
                "List consecutive endpoints without scale conversion.",
            ),
            (SWATCH,),
        ),
        Tool(
            "ruler",
            ("read_image_ruler", "inspect_repeat_calibration"),
            (
                "Read the photo ruler and its scope.",
                "Fetch calibrated ticks or an explicit scale gap.",
            ),
            (SWATCH,),
        ),
        Tool(
            "measure",
            ("measure_weave_repeat", "derive_photo_repeat"),
            (
                "Exact needs a same-plane, same-axis ruler and at least two equal consecutive motif gaps; otherwise give a supported bound or uncertainty.",
                "Return an exact repeat only with usable ruler scale and two or more consecutive matching intervals that agree. Otherwise report a bound or uncertainty.",
            ),
            (SWATCH,),
        ),
        Tool(
            "bench",
            ("read_bench_repeat", "lookup_manual_repeat"),
            (
                "Read the independent bench measurement.",
                "Get the manual warp-axis measurement without comparing.",
            ),
            (SWATCH,),
        ),
        Tool(
            "verify",
            ("compare_bench_repeat", "verify_repeat_claim"),
            (
                "Compare an image claim with the bench reading.",
                "Check an exact or minimum photo value against manual observation.",
            ),
            (SWATCH, CLAIM),
        ),
    ),
    (
        Task(
            "crop_evidence",
            (
                (
                    User(
                        (
                            "For {swatch}, list the matched endpoints and crop edge, in pixels only.",
                            "Show the motif landmarks and whether the crop edge was checked for {swatch}.",
                            "What consecutive matches can we see on {swatch}, and where does the image stop?",
                        )
                    ),
                    Call("endpoints", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ruler_evidence",
            (
                (
                    User(
                        (
                            "What ruler evidence does {swatch} have? Don't estimate the weave pitch.",
                            "Read the photo's scale and tell me if it applies to {swatch}.",
                            "For {swatch}, inspect the ruler ticks and whether they're in the fabric plane.",
                        )
                    ),
                    Call("ruler", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "derive_repeat",
            (
                (
                    User(
                        (
                            "Measure the weave repeat from the photos of {swatch}. A defensible lower bound is fine.",
                            "What's the repeat length of {swatch} from the image? Say if all we have is a bound or no usable scale.",
                            "Use the matches, crop and ruler to report only the strongest photo repeat claim for {swatch}.",
                        )
                    ),
                    Call("measure", swatch="{swatch}"),
                    Assistant(("{result.claim}. {result.basis}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "manual_reading",
            (
                (
                    User(
                        (
                            "What repeat did the bench operator measure for {swatch}? No photo estimate.",
                            "Look up the manual warp-axis reading for {swatch}, if one exists.",
                            "Only give me the independent bench measurement on {swatch}.",
                        )
                    ),
                    Call("bench", swatch="{swatch}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "corroborate",
            (
                (
                    User(
                        (
                            "Measure the photo repeat for {swatch} and check it against the independent bench reading.",
                            "Does the bench reading support whatever the image can establish for {swatch}? Keep conflicts visible.",
                            "Find the photo claim for {swatch}, then independently check it with the manual repeat. Don't change the record.",
                        )
                    ),
                    Call("measure", swatch="{swatch}", save_as="photo"),
                    Call("verify", swatch="{swatch}", claim="{photo.claim}"),
                    Assistant(("Image: {photo.claim}. {photo.basis} {result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_entry_evidence",
            (
                (
                    User(
                        (
                            "Before anyone fills the exact-repeat field on {swatch}, tell me what the photo alone supports.",
                            "The catalog wants a single exact value for {swatch}. Check whether its crop can justify one; leave the field alone.",
                            "Is the image enough to enter an exact repeat for {swatch}? Show the supported claim without writing it.",
                        )
                    ),
                    Call("measure", swatch="{swatch}"),
                    Assistant(
                        (
                            "Image claim: {result.claim}. {result.basis} Nothing was entered.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
