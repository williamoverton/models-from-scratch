"""Record toy-clock height only when independent views support stacking."""

from functools import partial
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


_LAYOUTS = ("flat stack", "recessed", "display prop")


def _records():
    rng = random.Random(6314)
    refs = rng.sample(range(10000, 99999), 2400)
    for ref in refs:
        body, base = rng.randint(45, 249), rng.randint(5, 43)
        layout = rng.randrange(len(_LAYOUTS))
        bench = _LAYOUTS[(layout + rng.choice((0, 0, 0, 0, 0, 1))) % len(_LAYOUTS)]
        side = _LAYOUTS[(layout + rng.choice((0, 0, 0, 0, 0, 2))) % len(_LAYOUTS)]
        if rng.randrange(5) == 0:
            side = "not visible"
        older_height = body + rng.randint(0, base)
        card = rng.choice(
            (
                "not filed",
                f"{body} mm (body alone)",
                f"{older_height} mm (older assembled reading)",
            )
        )
        yield f"TC{ref}", (body, base, bench, side, card)


_CLOCKS = dict(_records())


def _bench(clock):
    body, base, layout, _, _ = _CLOCKS[clock]
    return {"body_mm": str(body), "base_mm": str(base), "layout": layout}


def _side(clock):
    return {"layout": _CLOCKS[clock][3]}


def _card(clock):
    return {"height": _CLOCKS[clock][4]}


def _route(bench, side):
    if side == "not visible":
        return "obscured"
    if bench != side:
        return "disagree"
    return "height" if bench == "flat stack" else "separate"


def _height(clock, body_mm, base_mm):
    body, base, bench, side, _ = _CLOCKS[clock]
    if _route(bench, side) != "height" or (body_mm, base_mm) != (str(body), str(base)):
        return "Height not filed: measurements or stacking unverified."
    return f"Filed {body + base} mm assembled height: body over full base, no overlap."


def _separate(clock, body_mm, base_mm):
    body, base, bench, side, _ = _CLOCKS[clock]
    if _route(bench, side) != "separate" or (body_mm, base_mm) != (
        str(body),
        str(base),
    ):
        return "Observations not filed: measurements or arrangement unverified."
    return f"Logged body {body} mm and {bench} base {base} mm separately; assembled height unchanged."


def _cases(rng, count, *, route=None):
    pool = [
        {"clock": clock}
        for clock, row in _CLOCKS.items()
        if route is None or _route(*row[2:4]) == route
    ]
    return rng.sample(pool, count)


CLOCK = Parameter(("clock", "accession"))
BODY = Parameter(("body_mm", "case_mm"))
BASE = Parameter(("base_mm", "support_mm"))
BENCH = Call("bench", clock="{clock}", save_as="bench")
SIDE = Call("side", clock="{clock}", save_as="side")
REVIEW = User(
    (
        "For {clock}, compare the bench and side view. File summed height only for a confirmed flat stack. If both confirm a recess or display prop, log the two readings separately. Don't write if unclear.",
        "Update {clock}'s measurement card: add body and base only if bench and side view agree on flat stacking. For an agreed recess or prop, file separate readings instead. Leave it alone if they don't confirm geometry.",
        "Check {clock}'s bench measurements and side view. Record combined height for a confirmed flat stack, separate observations for a confirmed recess or display prop, and nothing if the setup isn't verified.",
    )
)


def _review(route):
    reads = (REVIEW, BENCH, SIDE)
    if route == "obscured":
        return (
            *reads,
            Assistant(
                (
                    "The side view doesn't show the join, so the bench layout isn't confirmed. Nothing filed.",
                )
            ),
        )
    if route == "disagree":
        return (
            *reads,
            Assistant(
                (
                    "Bench: {bench.layout}; side view: {side.layout}. The layout is disputed, so nothing was filed.",
                )
            ),
        )
    return (
        *reads,
        Call(
            route, clock="{clock}", body_mm="{bench.body_mm}", base_mm="{bench.base_mm}"
        ),
        Assistant(("{result}",)),
    )


SIMULATIONS = {
    "bench": (direct_case, _bench),
    "side": (direct_case, _side),
    "card": (direct_case, _card),
    "height": (direct_case, _height),
    "separate": (direct_case, _separate),
}

SCHEMA = Schema(
    id="toy_clock_accession_measurement_basis_card",
    offer_all_tools=True,
    tools=(
        Tool(
            "bench",
            ("read_bench_measurements", "bench_calipers"),
            (
                "Read detached body and full base heights in mm, plus bench layout.",
                "Get separate body and base readings and the bench's layout observation.",
            ),
            (CLOCK,),
        ),
        Tool(
            "side",
            ("read_side_view", "side_profile_layout"),
            (
                "Read independent side-view layout; a flat stack meets flush with no overlap.",
                "Read the profile's base geometry; flat stack means full base below the body.",
            ),
            (CLOCK,),
        ),
        Tool(
            "card",
            ("read_height_card", "catalog_height_basis"),
            (
                "Read the filed height and its basis.",
                "Get the catalog's existing height notation.",
            ),
            (CLOCK,),
        ),
        Tool(
            "height",
            ("file_stacked_height", "save_additive_height"),
            (
                "Sum and file body and base heights for a verified flat stack.",
                "Record assembled height from two additive millimeter readings.",
            ),
            (CLOCK, BODY, BASE),
        ),
        Tool(
            "separate",
            ("file_separate_readings", "save_body_base_notes"),
            (
                "Log body and base readings separately, without setting height.",
                "Store individual measurements without forming a combined height.",
            ),
            (CLOCK, BODY, BASE),
        ),
    ),
    tasks=(
        *(
            Task(route, (_review(route),), partial(_cases, route=route))
            for route in ("height", "separate", "disagree", "obscured")
        ),
        Task(
            "read_bench",
            (
                (
                    User(
                        (
                            "What are the two bench heights for {clock}? Keep them separate and tell me the bench layout.",
                            "Read {clock}'s detached body and full base measurements from the bench log, plus its layout.",
                            "Give me the raw bench measurements and setup for {clock}. Don't update the card.",
                        )
                    ),
                    BENCH,
                    Assistant(
                        (
                            "Bench: body {bench.body_mm} mm, base {bench.base_mm} mm; layout: {bench.layout}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_side",
            (
                (
                    User(
                        (
                            "What base geometry is visible in {clock}'s side view? Don't use the bench note.",
                            "Look up the side-profile layout for {clock}. I don't need measurements.",
                            "Read what the side image shows at {clock}'s base, without updating anything.",
                        )
                    ),
                    SIDE,
                    Assistant(("Side-view layout: {side.layout}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_card",
            (
                (
                    User(
                        (
                            "What height is filed on {clock}'s card and on what basis? Don't remeasure.",
                            "Show {clock}'s existing catalog height notation, not the bench readings.",
                            "Read the stored height for {clock} as filed, including its basis if recorded.",
                        )
                    ),
                    Call("card", clock="{clock}"),
                    Assistant(("Height on card: {result.height}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
