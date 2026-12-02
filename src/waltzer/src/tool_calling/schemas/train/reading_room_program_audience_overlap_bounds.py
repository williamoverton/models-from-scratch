"""Bound distinct signup counts from three session totals and partial pair counts."""

from itertools import product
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


def _bundles():
    rng = Random(27023)
    bundles = {}
    for serial in rng.sample(range(1000, 9999), 550):
        a, b, c, ab, ac, bc, abc = (rng.randint(0, 3) for _ in range(7))
        counts = (a + ab + ac + abc, b + ab + bc + abc, c + ac + bc + abc)
        overlap = (ab + abc, ac + abc, bc + abc)
        caps = (min(counts[:2]), min(counts[::2]), min(counts[1:]))
        pairs = []
        for observed, cap in zip(overlap, caps):
            mode = rng.randrange(4)
            if mode == 0:
                pairs.append("?")
            elif mode == 1:
                pairs.append(str(observed))
            else:
                low, high = rng.randint(0, observed), rng.randint(observed, cap)
                pairs.append(f"{low}-{high}")
        true_union = a + b + c + ab + ac + bc + abc
        roll = rng.random()
        if roll < 0.12:
            # Each pair alone is possible, but both B and C contain all of A.
            x, y, z = rng.randint(1, 4), rng.randint(4, 8), rng.randint(4, 8)
            counts, pairs = (x, y, z), [str(x), str(x), f"0-{x - 1}"]
            true_union = max(y, z)
        elif roll < 0.24:
            # Exact overlaps with nested audiences force one distinct count.
            pairs = [str(cap) for cap in caps]
            true_union = max(counts)
        # A separate hand tally can count a card twice or miss cards.
        desk = max(0, true_union + rng.choice((-4, -3, -1, 0, 0, 0, 1, 3, 4)))
        bundles[f"B{serial}"] = ("/".join(map(str, counts)), "/".join(pairs), desk)
    return bundles


BUNDLES = _bundles()


def _counts(ref):
    return {"counts": BUNDLES[ref][0], "order": "A/B/C"}


def _overlaps(ref):
    return {"pairs": BUNDLES[ref][1], "order": "AB/AC/BC; ? unknown"}


def _desk(ref):
    return {"tally": BUNDLES[ref][2], "scope": "distinct signups, desk hand count"}


def _pair_values(label, cap):
    if label == "?":
        return range(cap + 1)
    low, _, high = label.partition("-")
    return range(int(low), min(cap, int(high or low)) + 1)


def _limits(counts, pairs):
    a, b, c = map(int, counts.split("/"))
    pair_ranges = [
        _pair_values(label, cap)
        for label, cap in zip(pairs.split("/"), (min(a, b), min(a, c), min(b, c)))
    ]
    low = high = None
    for ab, ac, bc in product(*pair_ranges):
        # Every singleton cell must be nonnegative, and the triple fits in every pair.
        triple_min = max(0, ab + ac - a, ab + bc - b, ac + bc - c)
        triple_max = min(ab, ac, bc)
        if triple_min <= triple_max:
            base = a + b + c - ab - ac - bc
            lo, hi = base + triple_min, base + triple_max
            low = lo if low is None else min(low, lo)
            high = hi if high is None else max(high, hi)
    return low, high


def _bounds(counts, pairs):
    low, high = _limits(counts, pairs)
    if low is None:
        detail = "The totals and overlaps cannot all be true."
    elif low == high:
        detail = f"The records force exactly {low} distinct signups."
    else:
        detail = f"The defensible range is {low}–{high} distinct signups."
    return {"finding": detail}


def _cases(rng, count):
    for ref in rng.sample(list(BUNDLES), count):
        yield {"ref": ref}


def _compare_cases(rng, count):
    for case in _cases(rng, count):
        counts, pairs, tally = BUNDLES[case["ref"]]
        low, high = _limits(counts, pairs)
        if low is None:
            verdict = (
                "The signup inputs conflict, so they can't validate the desk tally."
            )
        elif not low <= tally <= high:
            verdict = "That rules out the desk tally."
        elif low == high:
            verdict = "The desk tally matches the only possible count."
        else:
            verdict = "The desk tally is within the bounds, but that alone doesn't establish it."
        yield {**case, "audit": tally, "verdict": verdict}


REF = Parameter(("ref", "session_bundle"))
TOOLS = (
    Tool(
        "counts",
        ("session_signup_totals", "read_headcounts"),
        (
            "Read per-session signup totals, A/B/C.",
            "Get individual session counts, not a combined count.",
        ),
        (REF,),
    ),
    Tool(
        "overlaps",
        ("signup_pair_overlap", "read_overlap_constraints"),
        (
            "Read pair-count ranges, AB/AC/BC.",
            "Get recorded overlap constraints between session pairs.",
        ),
        (REF,),
    ),
    Tool(
        "desk",
        ("read_desk_tally", "manual_unique_tally"),
        (
            "Read the separate desk hand count.",
            "Get the desk's distinct signup tally without reconciling it.",
        ),
        (REF,),
    ),
    Tool(
        "bounds",
        ("bound_unique_signups", "distinct_audience_range"),
        (
            "Bound union size from A/B/C totals and AB/AC/BC overlaps.",
            "Use partial pair counts and session totals to compute sharp distinct signup bounds.",
        ),
        (Parameter(("counts", "session_totals")), Parameter(("pairs", "pair_counts"))),
    ),
    Tool(
        "evidence",
        ("signup_bound_inputs", "read_counts_and_pairs"),
        (
            "Get session totals and pair constraints together.",
            "Read both numerical inputs to the signup bounds.",
        ),
        (REF,),
    ),
)


def _evidence(ref):
    return {
        "counts": BUNDLES[ref][0],
        "pairs": BUNDLES[ref][1],
        "order": "A/B/C totals; AB/AC/BC overlaps (? unknown)",
    }


def _read(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


def _estimate(task, prompts, reply, cases):
    return Task(
        task,
        (
            (
                User(prompts),
                Call("evidence", ref="{ref}", save_as="inputs"),
                Call("bounds", counts="{inputs.counts}", pairs="{inputs.pairs}"),
                Assistant((reply,)),
            ),
        ),
        cases,
    )


SCHEMA = Schema(
    "reading_room_program_audience_overlap_bounds",
    TOOLS,
    (
        _estimate(
            "bound_audience",
            (
                "What's the smallest and largest distinct signup count for {ref}?",
                "Bound the audience across {ref}; use the overlaps, not just the sum.",
                "How many different people may have signed up for {ref}? Give tight bounds.",
            ),
            "{result.finding}",
            _cases,
        ),
        _estimate(
            "reconcile_tally",
            (
                "The desk hand-counted {audit} distinct signups for {ref}. Does that fit the signup records?",
                "Compare the independent hand tally of {audit} for {ref} with the possible distinct signup counts.",
                "Could the desk's figure of {audit} unique signups for {ref} be right, given the totals and overlaps?",
            ),
            "{result.finding} {verdict}",
            _compare_cases,
        ),
        _read(
            "counts",
            (
                "Give me the separate signup totals for {ref}; don't combine them.",
                "How many signed up for each of A, B and C in {ref}?",
                "Pull just the session headcounts from {ref}.",
            ),
            "A/B/C totals: {result.counts}.",
        ),
        _read(
            "overlaps",
            (
                "What pair overlaps are on file for {ref}? Keep unknowns explicit.",
                "Read the cross-signup constraints in {ref}, without estimating audience size.",
                "I need the recorded AB, AC and BC intersections for {ref}, not headcounts.",
            ),
            "AB/AC/BC: {result.pairs} (? = unknown).",
        ),
        _read(
            "desk",
            (
                "I haven't approved a public total for {ref}; just tell me what the desk counted.",
                "What is the hand tally of distinct signups for {ref}? Don't reconcile it yet.",
                "Read the desk's count for {ref}, not a claim for publication.",
            ),
            "The desk counted {result.tally} distinct signups. That's the hand tally only.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "counts": (direct_case, _counts),
    "overlaps": (direct_case, _overlaps),
    "desk": (direct_case, _desk),
    "bounds": (direct_case, _bounds),
    "evidence": (direct_case, _evidence),
}
