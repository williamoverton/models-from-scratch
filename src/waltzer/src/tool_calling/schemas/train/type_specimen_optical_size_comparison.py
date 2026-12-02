"""Compare optical-size proofs without changing specimen settings."""

from fractions import Fraction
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


def _fixtures():
    rng = Random(285101)
    ids = iter(rng.sample(range(10000, 99999), 1536))
    for _ in range(512):
        ref, scale_ref, repeat_ref = (f"O{next(ids)}" for _ in range(3))
        size, other_size = rng.sample((9, 11, 14, 18), 2)
        text, other_text = rng.sample(
            ("Raven", "Minimum", "Quartz", "Vivid", "Woven"), 2
        )
        renderer, other_renderer = rng.sample(
            ("FreeType gray", "CoreText gray", "DirectWrite gray", "FreeType mono"), 2
        )
        mode = rng.choice(("matched", "matched", "matched", "text", "size", "renderer"))
        controls = {
            "text_A/B": [text, other_text if mode == "text" else text],
            "pt_A/B": [size, other_size if mode == "size" else size],
            "render_A/B": [
                renderer,
                other_renderer if mode == "renderer" else renderer,
            ],
            "shared": "same font build, features, DPI and tracking",
        }
        primary_scale = [rng.choice((1, 2, 4)), rng.choice((1, 2, 4))]
        repeat_scale = [rng.choice((1, 2, 4)), rng.choice((1, 2, 4))]
        base = rng.randrange(40, 91)
        primary_px = [base, base + rng.choice((-3, -2, 0, 2, 3))]
        axis = {"opsz_A": rng.choice((7, 8, 9)), "opsz_B": rng.choice((12, 16, 20, 24))}
        repeat_offset = rng.choice((-1, 0, 1))
        repeat_px = [width + repeat_offset for width in primary_px]
        repeat_px[1] += rng.choice((0, 0, 0, -1, 1))
        widths = {
            "width_ticks_A/B": [x * s for x, s in zip(primary_px, primary_scale)],
            "opsz_A/B": [axis["opsz_A"], axis["opsz_B"]],
            "scale_sheet": scale_ref,
            "repeat": repeat_ref,
        }
        repeat = {"width_ticks_A/B": [x * s for x, s in zip(repeat_px, repeat_scale)]}
        if rng.randrange(5) == 0:
            primary_scale[rng.randrange(2)] = None
        if rng.randrange(5) == 0:
            repeat_scale[rng.randrange(2)] = None
        scales = {
            "proof_ticks_per_px_A/B": primary_scale,
            "repeat_ticks_per_px_A/B": repeat_scale,
        }
        yield ref, (widths, controls, scales, repeat, axis)


PROOFS = dict(_fixtures())
SCALES = {row[0]["scale_sheet"]: row[2] for row in PROOFS.values()}
REPEATS = {row[0]["repeat"]: row[3] for row in PROOFS.values()}


def _widths(proof):
    return PROOFS[proof][0]


def _controls(proof):
    return PROOFS[proof][1]


def _scales(sheet):
    return SCALES[sheet]


def _repeat(capture):
    return REPEATS[capture]


def _axis(proof):
    return PROOFS[proof][4]


def _delta(widths, scales):
    if None in scales:
        return None
    a, b = (Fraction(width, scale) for width, scale in zip(widths, scales))
    return b - a


def _report(widths, controls, scales, repeat):
    mismatches = [
        name
        for name, key in (
            ("text", "text_A/B"),
            ("nominal size", "pt_A/B"),
            ("rendering", "render_A/B"),
        )
        if len(set(controls[key])) > 1
    ]
    if mismatches:
        return f"No optical comparison: {', '.join(mismatches)} differ between A and B."
    primary = _delta(widths["width_ticks_A/B"], scales["proof_ticks_per_px_A/B"])
    duplicate = _delta(repeat["width_ticks_A/B"], scales["repeat_ticks_per_px_A/B"])
    proof_text = "unavailable (missing scale)" if primary is None else f"{primary} px"
    repeat_text = (
        "unavailable (missing scale)" if duplicate is None else f"{duplicate} px"
    )
    agreement = (
        "Cannot verify."
        if None in (primary, duplicate)
        else "The deltas agree."
        if primary == duplicate
        else "The deltas disagree."
    )
    a, b = widths["opsz_A/B"]
    return (
        f"Controls match. Width at opsz {b} minus {a}: "
        f"proof {proof_text}; independent repeat {repeat_text}. {agreement}"
    )


def _cases(rng, count):
    for proof in rng.sample(tuple(PROOFS), count):
        widths, controls, scales, repeat, _ = PROOFS[proof]
        yield {
            "proof": proof,
            "sheet": widths["scale_sheet"],
            "comparison": _report(widths, controls, scales, repeat),
        }


PROOF = Parameter(("proof", "proof_ref"))
SHEET = Parameter(("sheet", "scale_ref"))
CAPTURE = Parameter(("capture", "repeat_ref"))
WIDTHS = Call("widths", proof="{proof}", save_as="widths")
CONTROLS = Call("controls", proof="{proof}", save_as="controls")
AXIS = Call("axis", proof="{proof}", save_as="axis")


def _task(name, prompts, calls, reply):
    return Task(name, [(User(prompts), *calls, Assistant((reply,)))], _cases)


SCHEMA = Schema(
    "type_specimen_optical_size_comparison",
    tools=(
        Tool(
            "widths",
            ("read_proof_widths", "proof_measurements"),
            (
                "Read width ticks, capture opsz labels and evidence refs.",
                "Fetch raw widths with optical settings and links.",
            ),
            (PROOF,),
        ),
        Tool(
            "controls",
            ("read_render_ticket", "proof_controls"),
            (
                "Read proof text, point sizes, and render controls.",
                "Fetch the A/B job settings excluding optical size.",
            ),
            (PROOF,),
        ),
        Tool(
            "scales",
            ("read_width_scales", "lookup_calibration"),
            (
                "Read documented proof and repeat ticks per px.",
                "Fetch A/B width calibrations by sheet.",
            ),
            (SHEET,),
        ),
        Tool(
            "repeat",
            ("read_repeat_widths", "repeat_measurements"),
            (
                "Read independent repeat width ticks for the same jobs.",
                "Fetch a second A/B capture by reference.",
            ),
            (CAPTURE,),
        ),
        Tool(
            "axis",
            ("read_opsz_settings", "proof_axis_values"),
            (
                "Read assigned optical settings for A and B.",
                "Fetch nominal opsz values, not measured widths.",
            ),
            (PROOF,),
        ),
    ),
    tasks=(
        _task(
            "compare",
            (
                "For {proof}, compare B minus A width only if text, size and rendering match. Use documented scales; check the independent repeat.",
                "Can we compare optical widths on {proof}? Check the controls, then give B–A in pixels from the proof and repeat where documented.",
                "On {proof}, verify the B minus A width delta against the repeat; require matched text, nominal size and rendering and documented scales.",
            ),
            (
                CONTROLS,
                WIDTHS,
                Call("scales", sheet="{widths.scale_sheet}", save_as="scales"),
                Call("repeat", capture="{widths.repeat}", save_as="repeat"),
            ),
            "{comparison}",
        ),
        _task(
            "raw_width",
            (
                "What raw width ticks are on {proof}? Don't convert them.",
                "Pull the A/B widths as logged for {proof}.",
                "I only need the unscaled width readings from {proof}.",
            ),
            (WIDTHS,),
            "A/B width ticks: {widths.width_ticks_A/B}.",
        ),
        _task(
            "inspect_controls",
            (
                "What text, nominal point sizes and rendering were used for each side of {proof}?",
                "Read the A/B job controls for {proof}; leave optical settings out.",
                "List the specimens, point sizes and render settings from the ticket for {proof}.",
            ),
            (CONTROLS,),
            "A/B text: {controls.text_A/B}; pt: {controls.pt_A/B}; rendering: {controls.render_A/B}. {controls.shared}.",
        ),
        _task(
            "inspect_axis",
            (
                "What opsz settings are assigned to A and B on {proof}? No changes.",
                "Read the two optical axis values for {proof}, not the resulting widths.",
                "I may change {proof} later. For now just tell me its A/B optical settings.",
            ),
            (AXIS,),
            "The assigned opsz values are A={axis.opsz_A}, B={axis.opsz_B}. Nothing changed.",
        ),
        _task(
            "inspect_calibration",
            (
                "Read the proof and repeat width scales on sheet {sheet}; include gaps.",
                "What's documented in ticks per px for the proof and repeat on sheet {sheet}?",
                "For calibration sheet {sheet}, list the A/B scale on each capture, without filling gaps.",
            ),
            (Call("scales", sheet="{sheet}", save_as="scales"),),
            "Ticks per px (A/B; None means undocumented): proof {scales.proof_ticks_per_px_A/B}; repeat {scales.repeat_ticks_per_px_A/B}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("widths", _widths),
        ("controls", _controls),
        ("scales", _scales),
        ("repeat", _repeat),
        ("axis", _axis),
    )
}
