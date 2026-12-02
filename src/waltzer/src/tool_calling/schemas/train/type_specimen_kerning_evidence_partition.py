"""Separate measured spacing differences from evidence of a kerning effect."""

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


def _fixtures():
    rng = Random(285103)
    ids = iter(rng.sample(range(10000, 99999), 1536))
    for _ in range(512):
        proof, sheet, check = (f"K{next(ids)}" for _ in range(3))
        pair = rng.choice(("AV", "To", "Wa", "Yo", "Ta", "FA"))
        build, other_build = rng.sample(
            ("Alder 1.2", "Vireo 2.0", "Vireo 2.1", "Quarry 3.1"), 2
        )
        tracking, other_tracking = rng.sample((-1, 0, 1), 2)
        liga, other_liga = rng.sample(("on", "off"), 2)
        kern, other_kern = rng.sample(("on", "off"), 2)
        mode = rng.choice(
            ("matched",) * 7 + ("build", "tracking", "feature", "unknown", "same_kern")
        )
        controls = {
            "font_A/B": [build, other_build if mode == "build" else build],
            "tracking_A/B": [
                tracking,
                other_tracking if mode == "tracking" else tracking,
            ],
            "liga_A/B": [liga, other_liga if mode == "feature" else liga],
            "kern_A/B": [kern, kern if mode == "same_kern" else other_kern],
            "rest": "same pair, size, axes, renderer and other features"
            if mode != "unknown"
            else "axes unrecorded",
        }
        scale_a, scale_b, repeat_a, repeat_b = (
            rng.choice((4, 8, 16)) for _ in range(4)
        )
        first = rng.randrange(6, 15)
        gap = rng.choice((-3, -2, -1, 0, 1, 2))
        repeat_first = first + rng.choice((-1, 0, 1))
        repeat_gap = gap + rng.choice((0, 0, 0, 0, -1, 1))
        raw = {
            "pair": pair,
            "gap_ticks": [first * scale_a, (first + gap) * scale_b],
            "calibration": sheet,
            "replicate": check,
        }
        replicate = {
            "gap_ticks": [
                repeat_first * repeat_a,
                (repeat_first + repeat_gap) * repeat_b,
            ]
        }
        scale = {"primary": [scale_a, scale_b], "repeat": [repeat_a, repeat_b]}
        for values in scale.values():
            if rng.randrange(6) == 0:
                values[rng.randrange(2)] = None
        note = {
            "caption": rng.choice(
                ("Optical proof", "Spacing proof", "Feature specimen")
            ),
            "pair": pair,
            "usage": rng.choice(("display", "caption", "body")),
        }
        yield proof, (raw, controls, scale, replicate, note)


PROOFS = dict(_fixtures())
SHEETS = {row[0]["calibration"]: row[2] for row in PROOFS.values()}
REPLICATES = {row[0]["replicate"]: row[3] for row in PROOFS.values()}


def _gaps(proof):
    return PROOFS[proof][0]


def _controls(proof):
    return PROOFS[proof][1]


def _scale(sheet):
    return SHEETS[sheet]


def _repeat(replicate):
    return REPLICATES[replicate]


def _caption(proof):
    return PROOFS[proof][4]


def _delta(gaps, scales):
    if None in scales:
        return None
    a, b = (Fraction(value, scale) for value, scale in zip(gaps, scales))
    return b - a


def _report(raw, controls, scales, repeat):
    primary = _delta(raw["gap_ticks"], scales["primary"])
    second = _delta(repeat["gap_ticks"], scales["repeat"])
    primary_text = "unknown (missing scale)" if primary is None else f"{primary} px"
    repeat_text = "unknown (missing scale)" if second is None else f"{second} px"
    verification = (
        "Cannot cross-check."
        if None in (primary, second)
        else "Replicate agrees."
        if primary == second
        else "Replicate contradicts the primary delta."
    )
    differences = [
        name
        for name, key in (
            ("font build", "font_A/B"),
            ("tracking", "tracking_A/B"),
            ("liga", "liga_A/B"),
        )
        if len(set(controls[key])) != 1
    ]
    if controls["rest"] == "axes unrecorded":
        differences.append("axes undocumented")
    if len(set(controls["kern_A/B"])) != 2:
        differences.append("no kern toggle")
    if differences:
        cause = f"Not isolated to kerning ({', '.join(differences)})."
    elif primary is None or second is None or primary != second:
        cause = "Only kern was varied, but the effect is not verified."
    elif primary == 0:
        cause = "Only kern was varied; no gap change was measured."
    else:
        cause = "With only kern varied, the replicated change supports a kerning effect for this pair."
    return f"{raw['pair']} gap B minus A: primary {primary_text}, replicate {repeat_text}. {verification} {cause}"


def _cases(rng, count):
    for proof in rng.sample(tuple(PROOFS), count):
        raw, controls, scales, repeat, _ = PROOFS[proof]
        yield {
            "proof": proof,
            "sheet": raw["calibration"],
            "report": _report(raw, controls, scales, repeat),
        }


PROOF = Parameter(("proof", "proof_ref"))
GAPS = Call("gaps", proof="{proof}", save_as="gaps")
CONTROLS = Call("controls", proof="{proof}", save_as="controls")


def _task(name, prompts, calls, reply):
    return Task(name, [(User(prompts), *calls, Assistant((reply,)))], _cases)


SCHEMA = Schema(
    "type_specimen_kerning_evidence_partition",
    tools=(
        Tool(
            "gaps",
            ("read_pair_gaps", "proof_gap_ticks"),
            (
                "Read raw A/B ink gaps and evidence links.",
                "Fetch gap ticks for the printed pair.",
            ),
            (PROOF,),
        ),
        Tool(
            "controls",
            ("read_kerning_controls", "spacing_job_controls"),
            (
                "Read A/B font and feature controls.",
                "Fetch the job's settings for attribution.",
            ),
            (PROOF,),
        ),
        Tool(
            "scale",
            ("read_gap_calibration", "gap_scale_sheet"),
            (
                "Read primary and replicate ticks per px.",
                "Fetch documented A/B scales for both captures.",
            ),
            (Parameter(("sheet", "calibration_ref")),),
        ),
        Tool(
            "repeat",
            ("read_gap_replicate", "second_gap_capture"),
            (
                "Read raw A/B gaps from an independent capture of the same jobs.",
                "Fetch independently measured gap ticks.",
            ),
            (Parameter(("replicate", "capture_ref")),),
        ),
        Tool(
            "caption",
            ("read_proof_label", "specimen_caption"),
            (
                "Read printed caption and intended use.",
                "Fetch the proof label, not evidence of spacing.",
            ),
            (PROOF,),
        ),
    ),
    tasks=(
        _task(
            "partition_evidence",
            (
                "On {proof}, normalize the primary and replicate B-minus-A gaps if documented. Does the evidence isolate kerning?",
                "Audit {proof}: what gap change do the two captures show in pixels, and can we attribute it just to kern?",
                "Compare the measured spacing on {proof} with the replicate. Keep B–A separate from any claim about the cause.",
            ),
            (
                GAPS,
                Call("scale", sheet="{gaps.calibration}", save_as="scale"),
                CONTROLS,
                Call("repeat", replicate="{gaps.replicate}", save_as="repeat"),
            ),
            "{report}",
        ),
        _task(
            "raw_gap",
            (
                "For {proof}, read the pair and A/B gap ticks; don't normalize them.",
                "What gap readings were logged on {proof} before conversion?",
                "Give me the raw measured spacing for the letter pair on {proof}.",
            ),
            (GAPS,),
            "{gaps.pair} A/B gap ticks: {gaps.gap_ticks}.",
        ),
        _task(
            "inspect_controls",
            (
                "What font and feature controls are recorded on {proof}? Don't infer any gap change.",
                "Before I consider changing {proof}, read the A/B job settings only.",
                "Lookup A/B font, tracking and features on {proof} and say what's held fixed.",
            ),
            (CONTROLS,),
            "A/B font {controls.font_A/B}; tracking {controls.tracking_A/B}; liga {controls.liga_A/B}; kern {controls.kern_A/B}; {controls.rest}.",
        ),
        _task(
            "inspect_calibration",
            (
                "Read the documented A/B scales from gap calibration {sheet} for both captures.",
                "What ticks per px are on sheet {sheet}? Include undocumented entries.",
                "Check which primary and replicate gap conversions are listed in {sheet}.",
            ),
            (Call("scale", sheet="{sheet}", save_as="scale"),),
            "A/B ticks per px: primary {scale.primary}; replicate {scale.repeat}. None means undocumented.",
        ),
        _task(
            "inspect_caption",
            (
                "Read the printed caption, pair and intended use on {proof}.",
                "What's {proof} labeled for? I don't need measurement evidence.",
                "Give me the caption and usage printed on {proof}, along with its pair.",
            ),
            (Call("caption", proof="{proof}", save_as="caption"),),
            "{caption.caption}; pair {caption.pair}; intended use: {caption.usage}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("gaps", _gaps),
        ("controls", _controls),
        ("scale", _scale),
        ("repeat", _repeat),
        ("caption", _caption),
    )
}
