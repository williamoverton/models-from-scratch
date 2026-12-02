"""Partition label slots at measured scale changes in a fictional miniature block."""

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


OUTCOMES = (
    "uniform",
    "mixed",
    "gap_allowed",
    "gap_barred",
    "other_cast",
    "proof_error",
)


def _bands(runs):
    return ";".join(f"{start}-{end}={scale}" for start, end, scale in runs)


def _partition(bounds, runs):
    start, end = bounds
    groups = []
    cursor = start
    for low, high, scale in runs:
        if cursor < low:
            groups.append((cursor, low - 1, "?"))
        if groups and groups[-1][2] == scale:
            groups[-1] = (groups[-1][0], high, scale)
        else:
            groups.append((low, high, scale))
        cursor = high + 1
    if cursor <= end:
        groups.append((cursor, end, "?"))
    return _bands(groups)


def _fixtures():
    rng = Random(42646)
    rows, press = {}, {}
    pending = list(OUTCOMES) * 192
    rng.shuffle(pending)
    numbers = rng.sample(range(1000, 9000), len(pending))
    tickets = rng.sample(range(1000, 9000), len(pending))
    seen = set()
    while pending:
        outcome = pending[-1]
        cast, alternate = rng.sample(("plaster", "wax", "resin", "clay"), 2)
        first, second = rng.sample(("1:12", "1:24", "1:48", "1:72", "1:87"), 2)
        lo = rng.randrange(6, 70)
        hi = lo + rng.randrange(6, 10)
        cut = rng.randrange(lo + 1, hi - 2)
        tail = rng.randrange(cut + 2, hi)
        bound = lo, hi
        if outcome in ("gap_allowed", "gap_barred"):
            runs = ((lo, cut, first), (tail, hi, second))
        else:
            runs = (
                (lo, cut, first),
                (cut + 1, hi, first if outcome == "uniform" else second),
            )
        survey = {
            "cast": alternate if outcome == "other_cast" else cast,
            "bands": _bands(runs),
        }
        unknown = {"gap_barred": "bar", "gap_allowed": "allow"}.get(outcome)
        if unknown is None:
            unknown = rng.choice(("allow", "bar"))
        signature = outcome, cast, survey["cast"], bound, runs, unknown
        if signature in seen:
            continue
        seen.add(signature)
        pending.pop()
        policy = {"cast": cast, "slots": f"{lo}-{hi}", "unknown": unknown}
        block, proof = f"B{numbers.pop()}", f"Q{tickets.pop()}"
        rows[block] = outcome, bound, runs, survey, policy, proof
        if outcome not in ("gap_barred", "other_cast"):
            # The press ledger uses its own stencil, which can be one slot out of date.
            if outcome == "uniform":
                printed = ((lo, hi, first),)
            elif outcome == "gap_allowed":
                printed = (
                    (lo, cut, first),
                    (cut + 1, tail - 1, "?"),
                    (tail, hi, second),
                )
            else:
                seam = cut + (outcome == "proof_error")
                printed = ((lo, seam, first), (seam + 1, hi, second))
            press[proof] = {"bands": _bands(printed)}
    return rows, press


ROWS, PRESS = _fixtures()


def _rule(block):
    return ROWS[block][4]


def _survey(block):
    return ROWS[block][3]


def _publish(block, bands):
    _, bounds, runs, survey, rule, proof = ROWS[block]
    expected = _partition(bounds, runs)
    if (
        survey["cast"] == rule["cast"]
        and ("?" not in expected or rule["unknown"] == "allow")
        and bands == expected
    ):
        return {"proof": proof}
    return {"status": "not published"}


def _press(proof):
    return PRESS.get(proof, {"status": "proof absent"})


def _key(block):
    slots = ROWS[block][4]["slots"]
    return f"For slots {slots}, ratios are model to imagined full size. ? means unmeasured, not an absent label."


def _cases(rng, count, *, outcome=None, printed_only=False):
    blocks = tuple(
        b
        for b, (tag, *_, proof) in ROWS.items()
        if (outcome is None or tag == outcome) and (not printed_only or proof in PRESS)
    )
    for block in rng.sample(blocks, count):
        _, bounds, runs, _, _, proof = ROWS[block]
        yield {"block": block, "ticket": proof, "bands": _partition(bounds, runs)}


PUBLISH = User(
    (
        "Publish the scale bands for tiny block {block} only if the rule and surveyed cast support them. Check the printed boundaries afterward.",
        "For model block {block}, split the directory at evidenced scale changes. Mark uncovered slots ? only if permitted; publish supported bands and verify the proof.",
        "Update {block}'s toy scale strip from measured bands if the approval rule allows it, then compare the print. Don't guess any gaps.",
    )
)
RULE = Call("rule", block="{block}", save_as="rule")
SURVEY = Call("survey", block="{block}", save_as="survey")


def _review(outcome):
    steps = (PUBLISH, RULE, SURVEY)
    if outcome == "gap_barred":
        reply = "Not published: the survey leaves a gap within {rule.slots}, and this rule bars unknown slots."
    elif outcome == "other_cast":
        reply = "Not published: the survey measured the {survey.cast} cast, not the authorized {rule.cast} cast."
    else:
        steps += (
            Call("publish", block="{block}", bands="{bands}", save_as="release"),
            Call("press", proof="{release.proof}", save_as="printed"),
        )
        reply = (
            "Published {bands}; print reads {printed.bands}. The seam shifted, so verification failed."
            if outcome == "proof_error"
            else "Published and verified {printed.bands}."
        )
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task, prompts, call, reply, *, printed_only=False):
    return Task(
        task,
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, printed_only=printed_only),
    )


BLOCK = Parameter(("block", "model_block"))
TICKET = Parameter(("proof", "strip_ticket"))
SCHEMA = Schema(
    id="miniature_street_directory_scale_change_boundary",
    tools=(
        Tool(
            "rule",
            ("read_strip_rule", "scale_band_policy"),
            (
                "Read authorized cast, inclusive slots, and unknown-slot policy.",
                "Get the cast, full slot span and gap rule.",
            ),
            (BLOCK,),
        ),
        Tool(
            "survey",
            ("read_scale_survey", "inspect_cast_bands"),
            (
                "Read cast and inclusive measured bands; gaps are unmeasured.",
                "Get measured scale runs; uncovered slots aren't surveyed.",
            ),
            (BLOCK,),
        ),
        Tool(
            "publish",
            ("publish_scale_strip", "file_block_bands"),
            (
                "File sorted inclusive start-end=scale bands, joined by semicolons; use ? for allowed gaps.",
                "Publish inclusive start-end=scale bands in order, semicolon-separated; ? for unknown.",
            ),
            (BLOCK, Parameter(("bands", "scale_runs"))),
        ),
        Tool(
            "press",
            ("read_scale_proof", "inspect_printed_strip"),
            (
                "Read independently printed scale bands by proof ticket.",
                "Check what the toy scale strip actually printed.",
            ),
            (TICKET,),
        ),
        Tool(
            "key",
            ("read_scale_key", "get_strip_legend"),
            (
                "Explain the model strip's ratios and ? mark.",
                "Read the scale-strip legend, not measured bands.",
            ),
            (BLOCK,),
        ),
    ),
    tasks=(
        *map(_review, OUTCOMES),
        _read(
            "strip_rule",
            (
                "What does the scale policy allow for {block}?",
                "Read {block}'s authorized cast, span and gap rule.",
                "Can the {block} strip include unknown slots? Read its rule.",
            ),
            RULE,
            "The {rule.cast} cast covers slots {rule.slots}; unknown slots: {rule.unknown}.",
        ),
        _read(
            "cast_survey",
            (
                "Give me the measured scale bands for {block}, not its published strip.",
                "Read the survey behind {block}.",
                "Which cast and slot bands did the {block} survey measure?",
            ),
            SURVEY,
            "Surveyed {survey.cast}: {survey.bands}.",
        ),
        _read(
            "press_proof",
            (
                "Read scale strip proof {ticket}.",
                "What actually printed on proof {ticket}?",
                "Show the bands in the press sample for {ticket}.",
            ),
            Call("press", proof="{ticket}", save_as="printed"),
            "The proof shows {printed.bands}.",
            printed_only=True,
        ),
        _read(
            "strip_legend",
            (
                "What does ? mean on {block}'s scale strip?",
                "Read the scale legend for {block}.",
                "How should I interpret the ratios and blank-scale marker on {block}?",
            ),
            Call("key", block="{block}"),
            "{result}",
        ),
    ),
    offer_all_tools=True,
)


SIMULATIONS = {
    "rule": (direct_case, _rule),
    "survey": (direct_case, _survey),
    "publish": (direct_case, _publish),
    "press": (direct_case, _press),
    "key": (direct_case, _key),
}
