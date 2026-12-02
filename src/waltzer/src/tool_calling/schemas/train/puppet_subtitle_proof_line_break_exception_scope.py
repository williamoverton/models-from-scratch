"""Apply a three-line exception only to its exact quotation, cue, and placement."""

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

QUOTES = (
    ("The paper moon", "waits over", "the bridge."),
    ("Bring the tin bird", "back before", "the last bell."),
    ("Follow the blue thread", "past the gate", "at noon."),
    ("The little lantern", "has not seen", "the sea."),
    ("Leave this key", "where the stairs", "turn left."),
    ("Nothing rustles", "behind the curtain", "after sunset."),
)
OUTCOMES = ("allowed", "shared", "other_cue", "other_quote")


def _fixtures():
    rng = Random(71183)
    layouts, exceptions = {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    pair_pools = {
        (waiver_applies, other_over_cap): []
        for waiver_applies in (False, True)
        for other_over_cap in (False, True)
    }
    for i in range(512 * len(OUTCOMES)):
        outcome = OUTCOMES[i % len(OUTCOMES)]
        proof = f"proof-{rng.getrandbits(44):011x}"
        cue, other = (str(n) for n in rng.sample(range(10, 100), 2))
        text, alternate = rng.sample(QUOTES, 2)
        marks = ".!?"
        ending = rng.choice(marks)
        text = (*text[:2], text[2][:-1] + ending)
        layouts[proof] = {cue: (text, outcome != "shared"), other: (alternate, True)}
        approved_quote = " ".join(text)
        if outcome == "other_quote":
            approved_quote = approved_quote[:-1] + rng.choice(marks.replace(ending, ""))
        waived, nonwaived = (other, cue) if outcome == "other_cue" else (cue, other)
        exceptions[proof] = (waived, approved_quote)
        if outcome == "other_cue":
            layouts[proof][other] = (text, True)
        other_over_cap = i // len(OUTCOMES) % 2 == 0
        if other_over_cap:
            pools[outcome].append((proof, cue))
        else:
            (first, middle, last), solo = layouts[proof][nonwaived]
            layouts[proof][nonwaived] = ((first, f"{middle} {last}"), solo)
        waiver_applies = outcome in ("allowed", "other_cue")
        pair_pools[waiver_applies, other_over_cap].append((proof, waived, nonwaived))
    return layouts, exceptions, pools, pair_pools


LAYOUTS, EXCEPTIONS, POOLS, PAIR_POOLS = _fixtures()


def _layout(proof, cue):
    lines, standalone = LAYOUTS[proof][cue]
    return {
        "quote": " ".join(lines),
        "lines": len(lines),
        "placement": "solo" if standalone else "shared",
    }


def _exception(proof):
    cue, quote = EXCEPTIONS[proof]
    return {"cue": cue, "quote": quote, "placement": "solo"}


def _standard(proof):
    return {"limit": 2} if proof in LAYOUTS else {"status": "proof not found"}


def _cues(proof):
    return {
        "cues": ", ".join(
            cue for cue, (lines, _) in LAYOUTS[proof].items() if len(lines) == 3
        )
    }


def _reflow(proof, cue):
    current, rule = _layout(proof, cue), _exception(proof)
    if current["lines"] != 3 or (cue, current["quote"], current["placement"]) == (
        rule["cue"],
        rule["quote"],
        rule["placement"],
    ):
        return {"status": "no reflow required"}
    first, middle, last = LAYOUTS[proof][cue][0]
    return {"wrap": f"{first} / {middle} {last}"}


def _cases(rng, count, *, outcome=None):
    pool = (
        POOLS[outcome]
        if outcome
        else tuple(item for group in POOLS.values() for item in group)
    )
    for proof, cue in rng.sample(pool, count):
        yield {"proof": proof, "cue": cue}


APPLY = User(
    (
        "On {proof}, leave cue {cue} alone only if its three-line exception covers that exact quote as a standalone. Otherwise rewrap it to two lines, keeping the text.",
        "Apply the quote exception to cue {cue} in {proof}. If it isn't an exact approved solo use, fix only its breaks to make two lines.",
        "For {proof} cue {cue}, keep three lines only for the approved standalone quote at that cue; reflow to two if not. Don't change words.",
    )
)
WHY = {
    "shared": "The quote is approved only solo; this capture shows shared placement.",
    "other_cue": "The exception names cue {exception.cue}, not {cue}.",
    "other_quote": "The cue matches but the captured quotation differs from the exact approved text.",
}


def _apply(outcome):
    steps = (
        APPLY,
        Call("layout", proof="{proof}", cue="{cue}", save_as="layout"),
        Call("exception", proof="{proof}", save_as="exception"),
    )
    if outcome == "allowed":
        trace = (
            *steps,
            Assistant(
                (
                    "Cue {cue} is the exact approved quotation and appears solo. Its three-line layout stays unchanged.",
                )
            ),
        )
    else:
        trace = (
            *steps,
            Call("reflow", proof="{proof}", cue="{cue}"),
            Assistant(
                (
                    WHY[outcome]
                    + " Rewrapped cue {cue}: {result.wrap} (slash marks the break).",
                )
            ),
        )
    return Task(outcome, (trace,), partial(_cases, outcome=outcome))


def _pair_cases(rng, count, *, waiver_applies, other_over_cap):
    for proof, waived, nonwaived in rng.sample(
        PAIR_POOLS[waiver_applies, other_over_cap], count
    ):
        left, right = rng.sample((waived, nonwaived), 2)
        yield {"proof": proof, "nonwaived": nonwaived, "left": left, "right": right}


PAIR = User(
    (
        "On {proof}, leave each of {left} and {right} alone if it's already two lines or has an exact solo exception. Rewrap only the named cues that exceed the cap without approval, keeping the wording.",
        "Check both {left} and {right} in {proof}. Rewrap a cue to two lines only if it's over two and the signed waiver doesn't apply. Don't edit text.",
        "Apply the two-line limit separately to {left} and {right} on {proof}. Keep compliant or waiver-covered wraps; change only the breaks of any remaining three-line cue.",
    )
)


def _pair(waiver_applies, other_over_cap):
    steps = (
        PAIR,
        Call("exception", proof="{proof}", save_as="exception"),
        Call("layout", proof="{proof}", cue="{left}", save_as="left_layout"),
        Call("layout", proof="{proof}", cue="{right}", save_as="right_layout"),
    )
    if waiver_applies:
        waived = "Kept cue {exception.cue} at three lines: its exact approved quotation appears solo."
    else:
        steps += (
            Call(
                "reflow", proof="{proof}", cue="{exception.cue}", save_as="waived_wrap"
            ),
        )
        waived = "Rewrapped cue {exception.cue} to two lines because its captured use falls outside the waiver."
    if other_over_cap:
        steps += (
            Call("reflow", proof="{proof}", cue="{nonwaived}", save_as="other_wrap"),
        )
        other = "Rewrapped cue {nonwaived}: three lines without a waiver."
    else:
        other = "Kept cue {nonwaived} untouched: it already has two lines."
    task_id = f"paired_{'waived' if waiver_applies else 'not_waived'}_{'long' if other_over_cap else 'short'}"
    cases = partial(
        _pair_cases, waiver_applies=waiver_applies, other_over_cap=other_over_cap
    )
    return Task(
        task_id,
        ((*steps, Assistant((f"{waived} {other} No wording changed.",))),),
        cases,
    )


def _lookup(tool, prompts, reply, **args):
    return Task(
        tool, ((User(prompts), Call(tool, **args), Assistant((reply,))),), _cases
    )


PROOF = Parameter(("proof", "layout_proof"))
CUE = Parameter(("cue", "subtitle_cue"))

SCHEMA = Schema(
    id="puppet_subtitle_proof_line_break_exception_scope",
    tools=(
        Tool(
            "layout",
            ("read_captured_cue", "proof_cue_layout"),
            (
                "Read proof text, line count, and solo/shared placement.",
                "Inspect the observed wrap and placement of a cue.",
            ),
            (PROOF, CUE),
        ),
        Tool(
            "exception",
            ("read_quote_exception", "standalone_wrap_waiver"),
            (
                "Read exact quotation, cue, and placement approved for three lines.",
                "Get the proof's signed wrap exception scope.",
            ),
            (PROOF,),
        ),
        Tool(
            "standard",
            ("read_line_limit", "base_wrap_standard"),
            (
                "Read the proof's ordinary line cap.",
                "Return the subtitle limit without exceptions.",
            ),
            (PROOF,),
        ),
        Tool(
            "cues",
            ("list_three_line_cues", "long_wrap_index"),
            (
                "List cues captured at three lines.",
                "Find three-line candidates in a proof.",
            ),
            (PROOF,),
        ),
        Tool(
            "reflow",
            ("apply_two_line_wrap", "rewrap_proof_cue"),
            (
                "Save a two-line wrap without editing cue text.",
                "Change breaks only for one disallowed three-line cue.",
            ),
            (PROOF, CUE),
        ),
    ),
    tasks=(
        *(_apply(outcome) for outcome in OUTCOMES),
        *(
            _pair(waiver_applies, other_over_cap)
            for waiver_applies in (True, False)
            for other_over_cap in (True, False)
        ),
        _lookup(
            "standard",
            (
                "What is the default line cap for {proof}, ignoring waivers?",
                "Look up the ordinary subtitle line limit on {proof}.",
                "For {proof}, how many lines are allowed without special approval?",
            ),
            "The ordinary cap is {result.limit} lines.",
            proof="{proof}",
        ),
        _lookup(
            "cues",
            (
                "Fix that three-line cue in {proof}; I don't remember its number. Which cues are at three lines?",
                "We need to rewrap one cue in {proof}, but I haven't picked it. List the three-line candidates.",
                "Before changing any breaks, tell me which cues came out at three lines in {proof}.",
            ),
            "Three-line cues: {result.cues}. I need the exact cue before changing a wrap.",
            proof="{proof}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "layout": (direct_case, _layout),
    "exception": (direct_case, _exception),
    "standard": (direct_case, _standard),
    "cues": (direct_case, _cues),
    "reflow": (direct_case, _reflow),
}
