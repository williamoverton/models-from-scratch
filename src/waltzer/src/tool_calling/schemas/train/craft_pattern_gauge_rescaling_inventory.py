"""Rescale a craft pattern from compatible measured stitch gauge, not stock alone."""

from decimal import Decimal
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

YARNS = ("Cove", "Aster", "Loom", "Bramble", "Dune")
NEEDLES = ("3mm", "3.5mm", "4mm", "5mm", "6mm")
FABRICS = ("garter", "rib", "moss", "stockinette")


def _cm(fraction):
    return format(Decimal(fraction.numerator) / Decimal(fraction.denominator), "f")


def _fixtures():
    rng = Random(627582)
    pattern_ids = rng.sample(range(1000, 10000), 440)
    swatch_ids = rng.sample(range(1000, 10000), 440)
    bin_ids = rng.sample(range(1000, 10000), 440)
    kinds = [i % 5 for i in range(440)]
    rng.shuffle(kinds)
    for pattern_id, swatch_id, bin_id, kind in zip(
        pattern_ids, swatch_ids, bin_ids, kinds
    ):
        choices = YARNS, NEEDLES, FABRICS
        scope = tuple(rng.choice(values) for values in choices)
        swatch_scope = list(scope)
        if kind == 4:
            slot = rng.randrange(len(scope))
            swatch_scope[slot] = rng.choice(
                [x for x in choices[slot] if x != scope[slot]]
            )
        edge = rng.randint(0, 8)
        repeat = rng.choice((4, 6, 8, 10, 12))
        stitches = rng.choice((10, 20, 25, 32, 40))
        span = rng.randint(5, 12)
        raw = edge + repeat * rng.randint(2, 12)
        if kind == 1:
            raw += repeat // 2  # exact tie
        elif kind == 2:
            raw += repeat // 2 + rng.choice((-1, 1))
        elif kind == 3:
            raw = rng.randrange(1, edge + repeat)
        target = _cm(Fraction(raw * span, stitches))
        stock = tuple(rng.randint(30, 225) for _ in range(rng.choice((1, 2, 3))))
        yield (
            f"K{pattern_id}",
            f"G{swatch_id}",
            f"Y{bin_id}",
            scope,
            tuple(swatch_scope),
            edge,
            repeat,
            stitches,
            span,
            target,
            stock,
        )


PATTERNS = {}
SWATCHES = {}
STOCK = {}
for (
    _p,
    _s,
    _b,
    _scope,
    _measured,
    _edge,
    _repeat,
    _stitches,
    _span,
    _target,
    _stock,
) in _fixtures():
    PATTERNS[_p] = (_s, _b, _scope, _edge, _repeat, _target)
    SWATCHES[_s] = (_measured, _stitches, _span)
    STOCK[_b] = (_scope[0], _stock)


def _pattern(pattern):
    swatch, _, scope, edge, repeat, _ = PATTERNS[pattern]
    return {"swatch": swatch, "scope": "/".join(scope), "edge": edge, "repeat": repeat}


def _swatch(swatch):
    scope, stitches, span = SWATCHES[swatch]
    return {"scope": "/".join(scope), "stitches": stitches, "span_cm": span}


def _size(pattern, swatch, target_cm, tie):
    _, _, required, edge, repeat, _ = PATTERNS[pattern]
    measured, stitches, span = SWATCHES[swatch]
    mismatch = [
        f"{label}: {actual} ≠ {need}"
        for label, actual, need in zip(("yarn", "needle", "fabric"), measured, required)
        if actual != need
    ]
    if mismatch:
        return {
            "finding": f"No count from this swatch; incompatible {', '.join(mismatch)}"
        }
    ideal = Fraction(target_cm) * stitches / span
    low = edge + repeat * max(1, (ideal - edge) // repeat)
    high = low + repeat
    low_err, high_err = abs(ideal - low), abs(ideal - high)
    pick = (
        high if high_err < low_err or (high_err == low_err and tie == "more") else low
    )
    width = _cm(Fraction(pick * span, stitches))
    detail = f" ({tie} stitches on a tie)" if low_err == high_err else ""
    return {"finding": f"{pick} stitches{detail}; measured-gauge width {width} cm"}


def _audit(swatch, counted, span_cm):
    _, stitches, span = SWATCHES[swatch]
    measured = Fraction(int(counted), int(span_cm))
    logged = Fraction(stitches, span)
    if measured == logged:
        return {
            "finding": f"Gauges agree: {stitches} stitches per {span} cm in the log"
        }
    return {
        "finding": f"Gauges differ: bench {counted} stitches/{span_cm} cm; log {stitches}/{span} cm"
    }


def _inventory(bin):
    yarn, lengths = STOCK[bin]
    return {
        "yarn": yarn,
        "logged_m": sum(lengths),
        "lots_m": "+".join(map(str, lengths)),
    }


def _cases(rng, count):
    for pattern in rng.sample(list(PATTERNS), count):
        swatch, bin, _, _, _, target = PATTERNS[pattern]
        _, stitches, span = SWATCHES[swatch]
        scale = rng.choice((1, 1, 2))
        yield {
            "pattern": pattern,
            "swatch": swatch,
            "bin": bin,
            "target": target,
            "tie": rng.choice(("fewer", "more")),
            "span": span * scale,
            "counted": stitches * scale + rng.choice((0, 0, -1, 1, 2)),
        }


PATTERN = Parameter(("pattern", "pattern_card"))
SWATCH = Parameter(("swatch", "gauge_sample"))
PULL_PATTERN = Call("pattern", pattern="{pattern}", save_as="rules")

SCHEMA = Schema(
    "craft_pattern_gauge_rescaling_inventory",
    (
        Tool(
            "pattern",
            ("read_stitch_repeat", "pattern_cast_on_rules"),
            (
                "Read edges, positive repeat, required yarn/needle/fabric, and swatch ref.",
                "Get fixed edge stitches, repeat size, sample scope and linked swatch.",
            ),
            (PATTERN,),
        ),
        Tool(
            "swatch",
            ("read_stitch_gauge", "measured_swatch_card"),
            (
                "Get measured stitches and span in cm plus yarn/needle/fabric.",
                "Read the swatch's exact gauge and measurement scope.",
            ),
            (SWATCH,),
        ),
        Tool(
            "size",
            ("resize_stitch_count", "nearest_pattern_width"),
            (
                "Use compatible gauge and edge + one or more repeats; choose nearest target cm, ties fewer/more.",
                "Find stitch count and width with a matching swatch and explicit fewer/more tie policy.",
            ),
            (
                PATTERN,
                SWATCH,
                Parameter(("target_cm", "desired_width_cm")),
                Parameter(("tie", "tie_preference")),
            ),
        ),
        Tool(
            "audit",
            ("compare_swatch_count", "audit_logged_gauge"),
            (
                "Compare independent stitches counted over a cm span with the swatch's recorded gauge.",
                "Check observed stitches per cm against the stored swatch ratio.",
            ),
            (
                SWATCH,
                Parameter(("counted", "bench_stitches")),
                Parameter(("span_cm", "bench_width_cm")),
            ),
        ),
        Tool(
            "inventory",
            ("read_yarn_bin_metres", "yarn_length_log"),
            (
                "Get logged yarn metres by lot and total, not a usage estimate.",
                "Read stock lengths without inferring how much a pattern needs.",
            ),
            (Parameter(("bin", "yarn_stock_ref")),),
        ),
    ),
    (
        Task(
            "pattern_rules",
            (
                (
                    User(
                        (
                            "What repeat and edge counts does {pattern} require? Include specified yarn, needle, fabric and linked swatch.",
                            "Read the stitch constraints, sample scope and swatch reference on {pattern}; don't resize it yet.",
                            "Show {pattern}'s fixed edge count, repeat size, yarn/needle/fabric and linked swatch.",
                        )
                    ),
                    PULL_PATTERN,
                    Assistant(
                        (
                            "{rules.edge} edge stitches plus one or more {rules.repeat}-stitch repeats. Yarn/needle/fabric: {rules.scope}; swatch {rules.swatch}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "swatch_only",
            (
                (
                    User(
                        (
                            "Read measured stitches and span on swatch {swatch}, with yarn, needle and fabric. No resizing.",
                            "What stitch gauge was actually measured for {swatch}, and in what yarn, needle and fabric?",
                            "For {swatch}, read the original count and measured width. Include the sample scope.",
                        )
                    ),
                    Call("swatch", swatch="{swatch}"),
                    Assistant(
                        (
                            "{result.stitches} stitches across {result.span_cm} cm. Yarn/needle/fabric: {result.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "rescale_width",
            (
                (
                    User(
                        (
                            "For {pattern}, use its linked swatch to find the allowed stitch count nearest {target} cm and resulting width. If tied, use {tie} stitches. Reject mismatched scope.",
                            "Resize {pattern} toward {target} cm with the linked gauge if compatible. Give the actual width and pick {tie} stitches on a tie.",
                            "What cast-on and width come closest to {target} cm under {pattern}'s repeat and edges? Use its linked compatible swatch; ties go to {tie} stitches.",
                        )
                    ),
                    PULL_PATTERN,
                    Call(
                        "size",
                        pattern="{pattern}",
                        swatch="{rules.swatch}",
                        target_cm="{target}",
                        tie="{tie}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_ruler_note",
            (
                (
                    User(
                        (
                            "I counted {counted} stitches over {span} cm on swatch {swatch}. Does my gauge match the original entry?",
                            "Compare my separate ruler check of {counted} stitches in {span} cm for {swatch} with its saved gauge.",
                            "Does the gauge record for {swatch} agree with my count, {counted} stitches/{span} cm? Don't change it.",
                        )
                    ),
                    Call(
                        "audit",
                        swatch="{swatch}",
                        counted="{counted}",
                        span_cm="{span}",
                    ),
                    Assistant(("{result.finding}. No record changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stock_is_not_usage",
            (
                (
                    User(
                        (
                            "What's in yarn bin {bin}, and can I say it's enough? I have width gauge but no usage estimate.",
                            "Read the available metres in {bin}. I don't have a consumption model, so don't promise the yarn will cover the project.",
                            "How much yarn is logged in {bin}? Can the metre total alone confirm sufficiency if I only know stitch gauge?",
                        )
                    ),
                    Call("inventory", bin="{bin}"),
                    Assistant(
                        (
                            "{result.yarn}: {result.logged_m} m logged ({result.lots_m} m by lot). Sufficiency is unknown without a yarn-use estimate.",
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
    name: (direct_case, fn)
    for name, fn in (
        ("pattern", _pattern),
        ("swatch", _swatch),
        ("size", _size),
        ("audit", _audit),
        ("inventory", _inventory),
    )
}
