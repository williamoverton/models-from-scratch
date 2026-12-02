"""Bound elapsed time between catalog marks with different archival precisions."""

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


_RULE_TEXT = {
    "down": "Whole seconds only. Each mark rounds down to its stated tick; a 1 s mark is exact.",
    "nearest": "Whole seconds only. Marks round to their nearest stated tick; exact half-ties round later.",
}


def _clock(second):
    return f"{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}"


def _round_mark(second, tick, rule):
    return (second + (tick // 2 if rule == "nearest" else 0)) // tick * tick


def _bounds(start, end, start_tick, end_tick, rule):
    start_low = start - (start_tick // 2 if rule == "nearest" else 0)
    end_low = end - (end_tick // 2 if rule == "nearest" else 0)
    return end_low - (start_low + start_tick - 1), end_low + end_tick - 1 - start_low


def _fixtures():
    rng = Random(318073)
    pairs, rules, duplicates = {}, {}, {}
    seen_pairs, seen_examples, seen_cutoffs = set(), set(), set()
    ids = iter(rng.sample(range(1100, 9999), 600))
    while len(pairs) < 200:
        start_tick, end_tick = rng.choice(
            ((1, 1), (1, 60), (60, 1), (60, 300), (300, 60), (300, 300))
        )
        begin = rng.randrange(8 * 3600, 15 * 3600)
        finish = begin + rng.randrange(950, 4500)
        rule = rng.choice(tuple(_RULE_TEXT))
        start, end = (
            _round_mark(begin, start_tick, rule),
            _round_mark(finish, end_tick, rule),
        )
        low, high = _bounds(start, end, start_tick, end_tick, rule)
        limits = (low - 1, low, (low + high + 1) // 2, high, high + 1)
        cutoff = rng.choice(limits)
        example = rule, rng.randrange(8 * 3600, 15 * 3600), rng.choice((60, 300))
        marks = start, end, start_tick, end_tick
        cutoff_case = low, high, cutoff
        if (
            marks in seen_pairs
            or example in seen_examples
            or cutoff_case in seen_cutoffs
        ):
            continue
        seen_pairs.add(marks)
        seen_examples.add(example)
        seen_cutoffs.add(cutoff_case)
        pair, card, slip = (f"{prefix}{next(ids)}" for prefix in ("P", "U", "D"))
        # An independent whole-second copy can disagree with the logged marks.
        observed = finish - begin + rng.choice((0, 0, 0, -317, 319))
        pairs[pair] = *marks, card, slip, *cutoff_case
        rules[card], duplicates[slip] = example, observed
    return pairs, rules, duplicates


PAIRS, RULES, DUPLICATES = _fixtures()


def _cases(rng, count):
    for pair in rng.sample(tuple(PAIRS), count):
        *_, card, slip, low, high, cutoff = PAIRS[pair]
        yield {
            "pair": pair,
            "card": card,
            "slip": slip,
            "low": low,
            "high": high,
            "cutoff": cutoff,
        }


def _pair(pair):
    start, end, left, right, card, slip, *_ = PAIRS[pair]
    return {
        "marks": f"{_clock(start)} ({left} s tick) → {_clock(end)} ({right} s tick), same day",
        "card": card,
        "slip": slip,
    }


def _rule(card):
    rule, second, tick = RULES[card]
    mark = _round_mark(second, tick, rule)
    return {
        "rule": _RULE_TEXT[rule],
        "example": f"{_clock(second)} → {_clock(mark)} at {tick} s",
    }


def _calculate(pair, card):
    start, end, left, right, linked_card, _, *_ = PAIRS[pair]
    if linked_card != card:
        return {"finding": "That precision card is not linked to this pair."}
    rule, _, _ = RULES[card]
    low, high = _bounds(start, end, left, right, rule)
    finding = f"Exactly {low} s." if low == high else f"{low}–{high} s, inclusive."
    return {"low": low, "high": high, "finding": finding}


def _threshold(low, high, cutoff):
    lo, hi, target = int(low), int(high), int(cutoff)
    if lo >= target:
        finding = "Yes, every supported elapsed time meets the cutoff."
    elif hi < target:
        finding = "No, every supported elapsed time falls short."
    else:
        finding = (
            "Indeterminate: some supported times meet the cutoff and others fall short."
        )
    return {"finding": finding}


def _compare(slip, low, high):
    seconds = DUPLICATES[slip]
    relation = (
        "The independent figure falls within these bounds."
        if int(low) <= seconds <= int(high)
        else "The independent figure conflicts with these bounds."
    )
    return {"seconds": seconds, "relation": relation}


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    id="kiln_log_elapsed_time_precision_bounds",
    offer_all_tools=True,
    tools=(
        Tool(
            "pair",
            ("read_precision_pair", "open_timestamp_marks"),
            (
                "Read catalog marks, tick sizes, and evidence links.",
                "Retrieve the raw timestamp pair and its precision metadata.",
            ),
            (Parameter(("pair", "entry")),),
        ),
        Tool(
            "rule",
            ("read_precision_rule", "lookup_rounding_card"),
            (
                "Show how an archive card interprets timestamp ticks.",
                "Read the recorded rounding rule without computing elapsed time.",
            ),
            (Parameter(("card", "rule_ref")),),
        ),
        Tool(
            "calculate",
            ("bound_elapsed_seconds", "compute_precision_interval"),
            (
                "Find inclusive elapsed-second bounds from a pair and its precision card.",
                "Apply recorded rounding to find exact elapsed time or its range.",
            ),
            (Parameter(("pair", "entry")), Parameter(("card", "rule_ref"))),
        ),
        Tool(
            "threshold",
            ("classify_elapsed_cutoff", "check_at_least_seconds"),
            (
                "Test whether an inclusive interval is wholly, partly, or never at least a cutoff.",
                "Classify inclusive second bounds against an at-least threshold.",
            ),
            (
                Parameter(("low", "min_seconds")),
                Parameter(("high", "max_seconds")),
                Parameter(("cutoff", "threshold")),
            ),
        ),
        Tool(
            "compare",
            ("compare_independent_elapsed", "check_duplicate_seconds"),
            (
                "Compare a separately recorded interval with the supplied inclusive second bounds.",
                "Check whether the duplicate slip's duration fits the elapsed range.",
            ),
            (
                Parameter(("slip", "duplicate_ref")),
                Parameter(("low", "min_seconds")),
                Parameter(("high", "max_seconds")),
            ),
        ),
    ),
    tasks=(
        _task(
            "elapsed_only",
            (
                "How much time elapsed on pair {pair} under precision card {card}? Give inclusive bounds if needed.",
                "Apply {card} to {pair} and report the exact second count or the range it can occupy.",
                "What elapsed time does {pair} support using rule card {card}? Keep uncertainty in the answer.",
            ),
            Call("calculate", pair="{pair}", card="{card}"),
            reply="{result.finding}",
        ),
        _task(
            "cutoff_only",
            (
                "Given inclusive elapsed bounds {low} to {high} seconds, is the time definitely at least {cutoff} seconds? Distinguish possible from impossible.",
                "The supported interval is [{low}, {high}] seconds. Does the at-least-{cutoff}-second catalog tag always, sometimes, or never fit?",
                "Check a cutoff of {cutoff} seconds (inclusive) against the interval {low}–{high} seconds; say if the evidence is mixed.",
            ),
            Call("threshold", low="{low}", high="{high}", cutoff="{cutoff}"),
            reply="{result.finding}",
        ),
        _task(
            "audit_duplicate",
            (
                "Find the supported elapsed range for {pair} with its linked precision card, then check the linked independent slip.",
                "Audit {pair}: compute the precision bounds and tell me if the separately recorded interval fits.",
                "With the records attached to {pair}, reconstruct the elapsed seconds and compare them with the independent duplicate.",
            ),
            Call("pair", save_as="source", pair="{pair}"),
            Call("calculate", save_as="bounds", pair="{pair}", card="{source.card}"),
            Call(
                "compare",
                slip="{source.slip}",
                low="{bounds.low}",
                high="{bounds.high}",
            ),
            reply="{bounds.finding} Slip {source.slip} records {result.seconds} s. {result.relation}",
        ),
        _task(
            "inspect_rule",
            (
                "What rounding rule and example are recorded on precision card {card}?",
                "Read {card}'s tick convention and its worked example; don't calculate elapsed time.",
                "Show how {card} rounds marks, including the example from the card.",
            ),
            Call("rule", card="{card}"),
            reply="{result.rule} Example: {result.example}.",
        ),
        _task(
            "hold_duration_note",
            (
                "I'm considering a duration annotation for {pair}, but don't write one. Read the original time marks and precisions.",
                "Show {pair}'s raw marks and their tick sizes before I decide whether to authorize an annotation.",
                "No catalog edits yet. Tell me exactly which times and tick sizes are cataloged under {pair}.",
            ),
            Call("pair", pair="{pair}"),
            reply="{result.marks}. Precision card {result.card}. No annotation made.",
        ),
    ),
)

SIMULATIONS = {
    "pair": (direct_case, _pair),
    "rule": (direct_case, _rule),
    "calculate": (direct_case, _calculate),
    "threshold": (direct_case, _threshold),
    "compare": (direct_case, _compare),
}
