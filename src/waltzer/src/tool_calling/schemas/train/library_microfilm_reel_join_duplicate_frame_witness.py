"""Count distinct indexed images across a join without equating overlap with duplication."""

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
    rng = Random(7862)
    joins, cards = {}, {}
    numbers = iter(rng.sample(range(10000, 99999), 1680))
    for _ in range(840):
        left, right = rng.randrange(35, 95), rng.randrange(35, 95)
        join, card = f"J{next(numbers)}", f"W{next(numbers)}"
        count = rng.randint(2, 4)
        pairs = tuple((left - count + i + 1, i + 1) for i in range(count))
        marks = []
        keys = iter(rng.sample(tuple("ABCDEFGH"), 2 * count))
        for _ in pairs:
            a, b = next(keys), next(keys)
            marks.append(rng.choice(((a, a), (a, a), (a, b), (a, None), (None, b))))
        joins[join] = (left, right, pairs, card)
        cards[card] = tuple(marks)
    return joins, cards


JOINS, CARDS = _fixtures()


def _counts(join):
    left, right, _, _ = JOINS[join]
    return {"left": left, "right": right, "total": left + right}


def _overlap(join):
    _, _, pairs, card = JOINS[join]
    return {
        "pairs": ", ".join(f"{left}/{right}" for left, right in pairs),
        "card": card,
    }


def _witness(card):
    marks = CARDS[card]
    return {"keys": ", ".join(f"{a or '?'}/{b or '?'}" for a, b in marks)}


def _bounds(join):
    left, right, _, card = JOINS[join]
    marks = CARDS[card]
    confirmed = sum(a == b for a, b in marks if a is not None and b is not None)
    unknown = sum(a is None or b is None for a, b in marks)
    return (
        left + right - confirmed - unknown,
        left + right - confirmed,
        confirmed,
        unknown,
    )


def _file(join, distinct):
    low, high, _, _ = _bounds(join)
    return {"status": "filed" if low == high and distinct == str(low) else "not filed"}


def _holdings(join):
    _, _, pairs, _ = JOINS[join]
    return {"scope": f"{len(pairs)} disjoint candidate pairs; no other indexed overlap"}


def _cases(rng, count, *, exact=None):
    pool = [join for join in JOINS if exact is None or (_bounds(join)[3] == 0) == exact]
    for join in rng.choices(pool, k=count):
        low, high, confirmed, unknown = _bounds(join)
        yield {
            "join": join,
            "card": JOINS[join][3],
            "low": low,
            "high": high,
            "confirmed": confirmed,
            "unknown": unknown,
        }


COUNT = User(
    (
        "For join {join}, bound the number of distinct indexed images. The candidate list is exhaustive and one-to-one. File a total only if exact.",
        "Count distinct images at {join}. Only listed pairs could match, with no shared frames. Enter the count only if the evidence settles it.",
        "Give me the supported distinct-image range for {join}. Treat the listed pairs as the only possibilities, and record a total only if there is no range.",
    )
)


def _count(exact, answer):
    trace = (
        COUNT,
        Call("counts", join="{join}", save_as="numbers"),
        Call("overlap", join="{join}", save_as="candidate"),
        Call("witness", card="{candidate.card}"),
    )
    if exact:
        trace += (Call("file", join="{join}", distinct="{low}", save_as="filing"),)
    return Task(
        "exact" if exact else "bounded",
        (trace + (Assistant((answer,)),),),
        partial(_cases, exact=exact),
    )


def _read(name, variants, answer, **args):
    return Task(
        name, ((User(variants), Call(name, **args), Assistant((answer,))),), _cases
    )


JOIN = Parameter(("join", "join_ref"))
SCHEMA = Schema(
    "library_microfilm_reel_join_duplicate_frame_witness",
    (
        Tool(
            "counts",
            ("indexed_counts", "reel_image_counts"),
            (
                "Get indexed-image counts before deduplication.",
                "Read both reel counts and their sum.",
            ),
            (JOIN,),
        ),
        Tool(
            "overlap",
            ("candidate_pairs", "join_overlap"),
            (
                "Read possible duplicate pairs and their witness card ID.",
                "List proposed frame matches and where to check them.",
            ),
            (JOIN,),
        ),
        Tool(
            "witness",
            ("witness_keys", "read_pair_card"),
            (
                "In pair order, give independently logged image keys left/right; equal keys match, ? is missing.",
                "Read left/right image identity keys from separate inventories; equal means duplicate, ? unknown.",
            ),
            (Parameter(("card", "witness_ref")),),
        ),
        Tool(
            "holdings",
            ("join_scope", "overlap_coverage"),
            (
                "Read whether the possible indexed overlap is exhaustively mapped.",
                "Describe candidate coverage for a reel join.",
            ),
            (JOIN,),
        ),
        Tool(
            "file",
            ("file_distinct_count", "record_join_total"),
            (
                "Record an exact verified distinct-image count.",
                "Save the deduplicated total for a proven join.",
            ),
            (JOIN, Parameter(("distinct", "unique_images"))),
        ),
    ),
    (
        _count(
            True,
            "{numbers.total} indexed images minus {confirmed} confirmed duplicates gives {low} distinct images. Total: {filing.status}.",
        ),
        _count(
            False,
            "There are {confirmed} confirmed and {unknown} unresolved pairs. The distinct count is {low}–{high}; I didn't file a total.",
        ),
        _read(
            "counts",
            (
                "What are the original counts on either side of {join}, before deduplication?",
                "For {join}, report each reel's index tally without applying any overlap.",
                "Give me left and right raw indexed-image counts for {join}.",
            ),
            "Left: {result.left}; right: {result.right}. Raw total: {result.total}.",
            join="{join}",
        ),
        _read(
            "overlap",
            (
                "Show proposed pairs at {join} and tell me where to verify them.",
                "Which frames are possible matches at {join}? Include the witness card reference.",
                "List the candidate frame pairs and associated witness slip for {join}; no deduplication yet.",
            ),
            "Candidate frame pairs (left/right): {result.pairs}. Witness card: {result.card}.",
            join="{join}",
        ),
        _read(
            "witness",
            (
                "Transcribe the left and right image keys on witness card {card}, in pair order.",
                "Give me the evidence recorded on {card}, including blank sides, without counting the images.",
                "Read the separate inventory keys on {card}. Keep the order and show where a key is missing.",
            ),
            "Witness keys, left/right (? means missing): {result.keys}.",
            card="{card}",
        ),
        _read(
            "holdings",
            (
                "Is the candidate map for {join} exhaustive, or might there be indexed overlap elsewhere?",
                "Check the scope of the candidate map at {join}, not the individual matches.",
                "Tell me what overlap the map at {join} covers without judging any pair.",
            ),
            "Scope: {result.scope}.",
            join="{join}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("counts", _counts),
        ("overlap", _overlap),
        ("witness", _witness),
        ("holdings", _holdings),
        ("file", _file),
    )
}
