"""Normalize archived baseline, leading, and cap-height measurements."""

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


METRICS = ("baseline", "leading", "cap height")


def _fixtures():
    rng = Random(285104)
    ids = iter(rng.sample(range(10000, 99999), 1536))
    to_raw = {
        "px": Fraction(1),
        "half-px ticks": Fraction(2),
        "pt at 96 dpi": Fraction(3, 4),
    }
    for _ in range(512):
        proof, method, survey = (f"B{next(ids)}" for _ in range(3))
        em, box = rng.choice((16, 20, 24)), rng.choice((40, 44, 48))
        a = [rng.choice((16, 20, 24)), em + rng.choice((4, 8, 12)), rng.choice((8, 12))]
        b = [value + rng.choice((-4, 0, 4)) for value in a]
        definitions = {"box_px": box, "em_px": em}
        raw = {"method": method, "survey": survey}
        for side, (baseline, pitch, cap) in zip(("A", "B"), (a, b)):
            unit = rng.choice(tuple(to_raw))
            origin = rng.choice(("top", "bottom"))
            leading = rng.choice(("pitch", "extra over em"))
            stored = (
                baseline if origin == "top" else box - baseline,
                pitch if leading == "pitch" else pitch - em,
                cap,
            )
            raw[side] = [int(value * to_raw[unit]) for value in stored]
            definitions[side] = [
                unit if rng.randrange(6) else "unknown",
                origin,
                leading,
            ]
        mode = rng.choice(("match",) * 6 + ("face", "layout", "render", "unknown"))
        controls = {
            "face/size": {
                "face": "different font builds",
                "unknown": "font build not recorded",
            }.get(mode, "match"),
            "layout frame": "different inset guides" if mode == "layout" else "match",
            "cap capture": "different antialiasing" if mode == "render" else "match",
        }
        offsets = [rng.choice((-1, 0, 1)) for _ in METRICS]
        second_a = [value + offset for value, offset in zip(a, offsets)]
        second_b = [value + offset for value, offset in zip(b, offsets)]
        if rng.randrange(3) == 0:
            second_b[rng.randrange(3)] += rng.choice((-1, 1))
        if rng.randrange(6) == 0:
            rng.choice((second_a, second_b))[rng.randrange(3)] = None
        yield proof, (raw, definitions, controls, {"A_px": second_a, "B_px": second_b})


PROOFS = dict(_fixtures())
METHODS = {row[0]["method"]: row[1] for row in PROOFS.values()}
SURVEYS = {row[0]["survey"]: row[3] for row in PROOFS.values()}


def _metrics(proof):
    return PROOFS[proof][0]


def _method(sheet):
    return METHODS[sheet]


def _controls(proof):
    return PROOFS[proof][2]


def _survey(capture):
    return SURVEYS[capture]


def _normalize(values, definitions, side):
    unit, origin, leading = definitions[side]
    factor = {
        "px": Fraction(1),
        "half-px ticks": Fraction(1, 2),
        "pt at 96 dpi": Fraction(4, 3),
    }.get(unit)
    if factor is None:
        return [None] * 3
    baseline, pitch, cap = (value * factor for value in values)
    if origin == "bottom":
        baseline = definitions["box_px"] - baseline
    if leading == "extra over em":
        pitch += definitions["em_px"]
    return [baseline, pitch, cap]


def _report(raw, definitions, controls, survey):
    a = _normalize(raw["A"], definitions, "A")
    b = _normalize(raw["B"], definitions, "B")
    report = []
    for i, name in enumerate(METRICS):
        issue = controls["face/size"]
        if issue == "match":
            issue = controls["cap capture" if i == 2 else "layout frame"]
        if issue != "match":
            report.append(f"{name}: not comparable ({issue})")
            continue
        primary = None if None in (a[i], b[i]) else b[i] - a[i]
        sa, sb = survey["A_px"][i], survey["B_px"][i]
        independent = None if None in (sa, sb) else sb - sa
        proof_text = "unknown (missing units)" if primary is None else str(primary)
        survey_text = "unobserved" if independent is None else str(independent)
        check = (
            "unverified"
            if None in (primary, independent)
            else "agree"
            if primary == independent
            else "disagree"
        )
        report.append(f"{name}: {proof_text} / {survey_text} ({check})")
    return "B minus A in px, proof / survey: " + "; ".join(report) + "."


def _cases(rng, count):
    for proof in rng.sample(tuple(PROOFS), count):
        raw, definitions, controls, survey = PROOFS[proof]
        yield {
            "proof": proof,
            "sheet": raw["method"],
            "report": _report(raw, definitions, controls, survey),
        }


PROOF = Parameter(("proof", "proof_ref"))
METRIC_READ = Call("metrics", proof="{proof}", save_as="logged")
CONTROLS = Call("controls", proof="{proof}", save_as="controls")


def _task(name, prompts, calls, reply):
    return Task(name, [(User(prompts), *calls, Assistant((reply,)))], _cases)


SCHEMA = Schema(
    "type_specimen_baseline_metrics_comparability",
    tools=(
        Tool(
            "metrics",
            ("read_baseline_metrics", "proof_measurements"),
            (
                "Read baseline, leading and cap height as logged, with evidence refs.",
                "Fetch raw A/B metric triples and their linked records.",
            ),
            (PROOF,),
        ),
        Tool(
            "method",
            ("read_metric_method", "box_conventions"),
            (
                "Read A/B units, baseline origin, leading convention and box/em sizes.",
                "Fetch the units and metric definitions documented on a method sheet.",
            ),
            (Parameter(("sheet", "method_ref")),),
        ),
        Tool(
            "controls",
            ("read_metric_controls", "layout_capture_controls"),
            (
                "Read A/B font-size, layout-frame and cap capture comparability.",
                "Fetch the job controls for layout and cap measurements.",
            ),
            (PROOF,),
        ),
        Tool(
            "survey",
            ("read_metric_survey", "independent_box_scan"),
            (
                "Read independent A/B pixel measurements: top baseline, line pitch, cap height.",
                "Fetch a scan of the same jobs in px: baseline from top, pitch, cap height.",
            ),
            (Parameter(("capture", "survey_ref")),),
        ),
        Tool(
            "label",
            ("read_metric_label", "metric_order"),
            (
                "Read the specimen's labeled metric order and evidence refs.",
                "Find the linked method and survey without opening their readings.",
            ),
            (PROOF,),
        ),
    ),
    tasks=(
        _task(
            "compare_metrics",
            (
                "Compare {proof}'s B minus A for baseline from top, line pitch and cap height in px. Check controls and verify against the independent survey.",
                "Can {proof}'s baseline, leading (line pitch) and cap-height changes be compared? Normalize to px from the top origin and check the survey.",
                "For {proof}, give comparable B–A deltas in pixels for top-based baseline, baseline-to-baseline leading and cap height. Cross-check the survey.",
            ),
            (
                METRIC_READ,
                Call("method", sheet="{logged.method}", save_as="method"),
                CONTROLS,
                Call("survey", capture="{logged.survey}", save_as="survey"),
            ),
            "{report}",
        ),
        _task(
            "raw_metrics",
            (
                "Read {proof}'s baseline, leading and cap height as recorded. No conversion.",
                "What are the A/B metric triples on {proof} before normalization?",
                "Give baseline, leading and cap-height readings verbatim from {proof}.",
            ),
            (METRIC_READ,),
            "Baseline, leading, cap height as logged: A {logged.A}; B {logged.B}.",
        ),
        _task(
            "inspect_method",
            (
                "Give the units, origins and leading conventions from method sheet {sheet}, including missing entries.",
                "Check how method sheet {sheet} defines baseline origin and leading and what units it uses.",
                "Read the measurement conventions, box and em sizes on {sheet}; don't compare measurements.",
            ),
            (Call("method", sheet="{sheet}", save_as="method"),),
            "Unit, origin, leading: A {method.A}; B {method.B}. Box {method.box_px} px; em {method.em_px} px.",
        ),
        _task(
            "inspect_controls",
            (
                "I may revise {proof} later. Just read the font, frame and cap capture controls now.",
                "What comparability controls are documented for {proof}? Don't give deltas.",
                "On {proof}, did face/size, layout-frame and cap capture controls match?",
            ),
            (CONTROLS,),
            "Face/size: {controls.face/size}; layout frame: {controls.layout frame}; cap capture: {controls.cap capture}.",
        ),
        _task(
            "locate_records",
            (
                "Find the method and independent survey references listed on {proof}; don't read either record.",
                "What method sheet and survey are linked from the metric label for {proof}?",
                "Read the metric order and linked evidence IDs on {proof}, not any values.",
            ),
            (Call("label", proof="{proof}", save_as="label"),),
            "{label.order}; method {label.method}; survey {label.survey}.",
        ),
    ),
    offer_all_tools=True,
)


def _label(proof):
    raw = _metrics(proof)
    return {
        "order": "baseline, leading, cap height",
        "method": raw["method"],
        "survey": raw["survey"],
    }


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("metrics", _metrics),
        ("method", _method),
        ("controls", _controls),
        ("survey", _survey),
        ("label", _label),
    )
}
