"""Check a subtitle inset against the exact display target and a separate proof measurement."""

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

ASPECTS = ("16:9", "4:3", "9:16", "21:9", "1:1")
OUTCOMES = ("confirmed", "drift_above", "drift_below", "wrong_aspect", "short")


def _fixtures():
    rng = Random(41673)
    displays, margins, captures, proofs = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    observations = set()
    i = 0
    while len(observations) < 256 * len(OUTCOMES):
        outcome = OUTCOMES[i % len(OUTCOMES)]
        i += 1
        if len(pools[outcome]) == 256:
            continue
        show, display, proof = (
            f"{prefix}-{rng.getrandbits(48):012x}"
            for prefix in ("show", "screen", "proof")
        )
        aspect, alternate = rng.sample(ASPECTS, 2)
        minimum = rng.randrange(5, 21)
        below = range(1, min(minimum, 8))
        saved = (
            minimum + rng.randrange(1, 8)
            if outcome != "short"
            else minimum - rng.choice(below)
        )
        if outcome == "drift_above":
            measured = minimum + rng.choice(
                tuple(offset for offset in range(1, 9) if minimum + offset != saved)
            )
        elif outcome == "drift_below":
            measured = minimum - rng.choice(below)
        else:
            measured = saved
        capture_aspect = alternate if outcome == "wrong_aspect" else aspect
        observed = (outcome, aspect, minimum, saved, capture_aspect, measured)
        if observed in observations:
            continue
        observations.add(observed)
        displays[display] = {"aspect": aspect, "min_bottom_pct": minimum}
        margins[show] = {aspect: saved, alternate: rng.randrange(4, 15)}
        captures[proof] = {"aspect": capture_aspect, "measured_bottom_pct": measured}
        proofs[show] = proof
        pools[outcome].append((show, display, proof))
    return displays, margins, captures, proofs, pools


DISPLAYS, MARGINS, CAPTURES, PROOFS, POOLS = _fixtures()


def _display(display):
    return DISPLAYS[display]


def _inset(show, aspect):
    return {"bottom_pct": MARGINS[show][aspect]}


def _capture(show, proof):
    return (
        CAPTURES[proof]
        if PROOFS.get(show) == proof
        else {"status": "not a proof for this show"}
    )


def _aspects(show):
    return {"aspects": ", ".join(MARGINS[show])}


def _proof_ref(show):
    return {"proof": PROOFS[show]}


def _cases(rng, count, *, outcome=None):
    pool = (
        POOLS[outcome]
        if outcome
        else tuple(row for group in POOLS.values() for row in group)
    )
    for show, display, proof in rng.sample(pool, count):
        yield {"show": show, "display": display, "proof": proof}


CHECK = User(
    (
        "For {show} on {display}, compare the saved bottom inset with proof {proof} and check the minimum. Leave the performance alone.",
        "Does {proof} match the saved clearance for {show} and meet {display}'s minimum at its exact aspect? No edits.",
        "Audit {show}'s bottom safe area for {display} against capture {proof}: report setting agreement and minimum compliance, no changes.",
    )
)
FINDINGS = {
    "confirmed": "Verified for {target.aspect}: saved and measured {saved.bottom_pct}%, meeting the {target.min_bottom_pct}% minimum.",
    "drift_above": "At {target.aspect}, the proof measures {capture.measured_bottom_pct}% versus {saved.bottom_pct}% saved. They differ, but the proof meets the {target.min_bottom_pct}% minimum.",
    "drift_below": "At {target.aspect}, the proof measures {capture.measured_bottom_pct}% versus {saved.bottom_pct}% saved. They differ, and the proof fails the {target.min_bottom_pct}% minimum.",
    "wrong_aspect": "The capture is {capture.aspect}, not {target.aspect}. It cannot confirm either the {saved.bottom_pct}% setting or compliance with the {target.min_bottom_pct}% screen minimum.",
    "short": "At {target.aspect}, setting and proof agree at {saved.bottom_pct}%, below the {target.min_bottom_pct}% screen minimum.",
}


def _check(outcome):
    trace = (
        CHECK,
        Call("display", display="{display}", save_as="target"),
        Call("inset", show="{show}", aspect="{target.aspect}", save_as="saved"),
        Call("capture", show="{show}", proof="{proof}", save_as="capture"),
        Assistant((FINDINGS[outcome] + " No changes made.",)),
    )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


SHOW = Parameter(("show", "performance"))
DISPLAY = Parameter(("display", "screen_ref"))
PROOF = Parameter(("proof", "capture_ref"))

SCHEMA = Schema(
    id="puppet_subtitle_proof_safe_area_scope",
    tools=(
        Tool(
            "display",
            ("read_display_target", "screen_safe_spec"),
            (
                "Read screen aspect and required bottom gap.",
                "Get display ratio and bottom minimum.",
            ),
            (DISPLAY,),
        ),
        Tool(
            "inset",
            ("read_subtitle_inset", "saved_caption_margin"),
            (
                "Read saved bottom inset for an exact aspect.",
                "Look up a show's bottom margin at one ratio.",
            ),
            (SHOW, Parameter(("aspect", "screen_ratio"))),
        ),
        Tool(
            "capture",
            ("read_proof_measurement", "captured_safe_gap"),
            (
                "Read independent proof aspect and measured bottom gap.",
                "Get observed geometry from a captured proof.",
            ),
            (SHOW, PROOF),
        ),
        Tool(
            "aspects",
            ("list_inset_aspects", "subtitle_ratio_index"),
            (
                "List aspects with saved insets for a show.",
                "Find configured subtitle ratios.",
            ),
            (SHOW,),
        ),
        Tool(
            "proof_ref",
            ("find_subtitle_proof", "current_capture_ref"),
            (
                "Look up the show's filed proof reference.",
                "Get the capture ID from the proof register.",
            ),
            (SHOW,),
        ),
    ),
    tasks=(
        *(_check(outcome) for outcome in OUTCOMES),
        _lookup(
            "display",
            (
                "What aspect and bottom clearance does {display} require?",
                "Read the subtitle screen spec for {display}.",
                "Tell me the ratio and minimum bottom gap on {display}, not a show setting.",
            ),
            "{display}: {result.aspect}, at least {result.min_bottom_pct}% below the subtitles.",
            display="{display}",
        ),
        _lookup(
            "capture",
            (
                "What bottom gap and aspect did {proof} actually capture for {show}?",
                "Read the measured clearance, not the setting, from {show} proof {proof}.",
                "Give me the recorded aspect and bottom gap in {proof} for {show}.",
            ),
            "The capture measured {result.measured_bottom_pct}% at {result.aspect}.",
            show="{show}",
            proof="{proof}",
        ),
        _lookup(
            "aspects",
            (
                "Which screen ratios already have subtitle insets for {show}?",
                "List {show}'s configured aspects; don't guess which screen we'll use.",
                "I haven't picked the display for {show}. Which subtitle ratios are on file?",
            ),
            "Configured aspects: {result.aspects}. No display selected or settings changed.",
            show="{show}",
        ),
        _lookup(
            "proof_ref",
            (
                "Which proof capture is filed for {show}? No audit yet.",
                "Find {show}'s proof ID for me.",
                "Get the registered subtitle capture reference for {show}.",
            ),
            "The filed proof is {result.proof}.",
            show="{show}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "display": (direct_case, _display),
    "inset": (direct_case, _inset),
    "capture": (direct_case, _capture),
    "aspects": (direct_case, _aspects),
    "proof_ref": (direct_case, _proof_ref),
}
