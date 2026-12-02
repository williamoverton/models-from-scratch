"""Deduplicate fictional anonymous branch aggregates using feasible Venn counts."""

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


def _union_bounds(margins, overlaps):
    a, b, c = margins.values()
    ab, ac = overlaps["AB"], overlaps["AC"]
    bc, triple = overlaps.get("BC"), overlaps.get("ABC")
    if not (0 <= ab <= min(a, b) and 0 <= ac <= min(a, c)):
        return None
    low = max(0, ab + ac - a)
    high = min(ab, ac)
    if bc is not None:
        low = max(low, ab + bc - b, ac + bc - c)
        high = min(high, bc)
    if triple is not None:
        low = max(low, triple)
        high = min(high, triple)
    if low > high:
        return None
    total = a + b + c - ab - ac
    if bc is None:
        # For any feasible triple, at most the smaller outside-A remainder can also overlap.
        return total - min(b - ab, c - ac), total
    return total - bc + low, total - bc + high


def _catalog():
    rng = Random(654934)
    boards, packets = {}, {}
    pools = {
        kind: []
        for kind in (
            "exact",
            "exact_conflict",
            "range_ok",
            "range_conflict",
            "impossible",
        )
    }
    outcomes = list(pools) * 192
    rng.shuffle(outcomes)
    board_ids = rng.sample(range(10000, 99000), len(outcomes))
    packet_ids = rng.sample(range(10000, 99000), len(board_ids))
    for board_id, packet_id, kind in zip(board_ids, packet_ids, outcomes, strict=True):
        a, b, c, ab, ac, bc, abc = (rng.randrange(1, 14) for _ in range(7))
        margins = {
            "A": a + ab + ac + abc,
            "B": b + ab + bc + abc,
            "C": c + ac + bc + abc,
        }
        overlaps = {"AB": ab + abc, "AC": ac + abc, "BC": bc + abc, "ABC": abc}
        placard = a + b + c + ab + ac + bc + abc
        if kind.startswith("range"):
            del overlaps["ABC"]
            if rng.randrange(2):
                del overlaps["BC"]
        if kind == "impossible":
            fault = rng.randrange(3)
            if fault == 0 and overlaps["AB"] + overlaps["AC"] > margins["A"]:
                overlaps["ABC"] = 0
            elif fault == 1:
                overlaps["ABC"] = min(
                    overlaps["AB"], overlaps["AC"], overlaps["BC"]
                ) + rng.randrange(1, 4)
            else:
                overlaps["AB"] = min(margins["A"], margins["B"]) + rng.randrange(1, 4)
        bounds = _union_bounds(margins, overlaps)
        if kind in ("exact_conflict", "range_conflict"):
            lower, upper = bounds
            placard = rng.choice(
                (lower - rng.randrange(1, 4), upper + rng.randrange(1, 4))
            )
        window = rng.choice(
            ("April fair", "July quest", "August trail", "October sprint")
        )
        board, packet = f"M{board_id}", f"P{packet_id}"
        boards[board] = (margins, packet, placard, bounds, window)
        packets[packet] = overlaps
        pools[kind].append(board)
    return boards, packets, pools


BOARDS, PACKETS, POOLS = _catalog()


def _margins(board):
    counts, packet, _, _, window = BOARDS[board]
    return {"counts": counts, "overlap_packet": packet, "window": window}


def _overlaps(packet):
    return {"inclusive_intersections": PACKETS[packet]}


def _placard(board):
    return {"unique_claim": BOARDS[board][2]}


def _coverage(board):
    overlaps = PACKETS[BOARDS[board][1]]
    return {
        "known": ", ".join(overlaps),
        "unknown": ", ".join(sorted({"AB", "AC", "BC", "ABC"} - overlaps.keys()))
        or "none",
    }


def _basis(board):
    return {
        "window": BOARDS[board][4],
        "unit": "anonymous challenge bookmarks; counted once per branch",
    }


def _cases(rng, count, *, kind=None):
    for board in rng.sample(POOLS[kind] if kind else tuple(BOARDS), count):
        _, packet, _, bounds, _ = BOARDS[board]
        lower, upper = bounds if bounds is not None else (None, None)
        yield dict(
            board=board,
            packet=packet,
            lower=lower,
            upper=upper,
            unknown=", ".join(
                sorted({"AB", "AC", "BC", "ABC"} - PACKETS[packet].keys())
            ),
        )


AUDIT = User(
    (
        "Deduplicate branches A, B and C for {board}. Give the exact union, tight bounds or inconsistency. Check the independent placard only if the inputs are feasible.",
        "For {board}, use inclusive overlaps to find the exact or narrowest possible unique count. If feasible, compare it with the separately counted placard.",
        "Audit the merged total on {board}. Missing intersections aren't zero: give a tight range if needed, and compare the placard only if the aggregates can coexist.",
    )
)
FINDINGS = {
    "exact": "Inclusion–exclusion gives exactly {lower} unique bookmarks. The independent placard agrees.",
    "exact_conflict": "Inclusion–exclusion gives exactly {lower}, but the independent placard claims {poster.unique_claim}. The placard disagrees; nothing changed.",
    "range_ok": "With {unknown} unknown, the tight union is {lower}–{upper}. The placard's {poster.unique_claim} is possible, not confirmed.",
    "range_conflict": "With {unknown} unknown, the tight union is {lower}–{upper}. The independent placard's {poster.unique_claim} lies outside it; nothing changed.",
    "impossible": "The counts require a negative region in the three-branch breakdown. No union is feasible, so I didn't check or change the placard.",
}


def _audit(kind):
    check = (
        ()
        if kind == "impossible"
        else (Call("placard", save_as="poster", board="{board}"),)
    )
    return Task(
        kind,
        (
            (
                AUDIT,
                Call("margins", save_as="totals", board="{board}"),
                Call("overlaps", packet="{totals.overlap_packet}"),
                *check,
                Assistant((FINDINGS[kind],)),
            ),
        ),
        partial(_cases, kind=kind),
    )


def _lookup(tool, prompts, reply, **argument):
    return Task(
        tool, ((User(prompts), Call(tool, **argument), Assistant((reply,))),), _cases
    )


BOARD = Parameter(("board", "merge_ref"))
PACKET = Parameter(("packet", "overlap_ref"))
SCHEMA = Schema(
    "library_bookmark_challenge_branch_merge_deduction",
    (
        Tool(
            "margins",
            ("branch_counts", "read_margins"),
            (
                "Read branch counts and their overlap packet reference.",
                "Fetch aggregate margins, common window and intersection index.",
            ),
            (BOARD,),
        ),
        Tool(
            "overlaps",
            ("inclusive_overlaps", "read_intersections"),
            (
                "Read known inclusive intersections; omission means unknown.",
                "Get reported pair and triple intersections, not exclusive segments.",
            ),
            (PACKET,),
        ),
        Tool(
            "placard",
            ("read_merge_placard", "posted_unique_claim"),
            (
                "Read the separately counted placard total.",
                "Get the independent merged count claim without computing overlaps.",
            ),
            (BOARD,),
        ),
        Tool(
            "coverage",
            ("overlap_coverage", "known_intersections"),
            (
                "List known and missing overlap fields, not their values.",
                "Check which intersections were reported without reading counts.",
            ),
            (BOARD,),
        ),
        Tool(
            "basis",
            ("merge_counting_basis", "read_count_scope"),
            (
                "Read the reporting window and counted unit.",
                "Identify the time window and scope shared by branch totals.",
            ),
            (BOARD,),
        ),
    ),
    (
        *(_audit(kind) for kind in FINDINGS),
        _lookup(
            "margins",
            (
                "What are the unmerged counts on {board}?",
                "Just read the per-branch totals for {board}.",
                "Show me A, B and C's separate totals on {board}, not the union.",
            ),
            "Branch counts: {result.counts}.",
            board="{board}",
        ),
        _lookup(
            "overlaps",
            (
                "Read the reported intersections in packet {packet}.",
                "What overlap values does {packet} contain?",
                "Give me the known inclusive intersections for {packet}, without estimating missing ones.",
            ),
            "Known inclusive intersections: {result.inclusive_intersections}. Omitted fields are unknown.",
            packet="{packet}",
        ),
        _lookup(
            "placard",
            (
                "What unique count is printed on {board}'s placard?",
                "Read the posted merge total for {board}; no math.",
                "What did the separate counter post for {board}?",
            ),
            "The independent placard claims {result.unique_claim} unique bookmarks.",
            board="{board}",
        ),
        _lookup(
            "coverage",
            (
                "Which intersections are missing for {board}?",
                "List which overlaps are known for {board}, without the values.",
                "Check overlap coverage for {board}; no union calculation.",
            ),
            "Known: {result.known}. Unknown: {result.unknown}.",
            board="{board}",
        ),
        _lookup(
            "basis",
            (
                "What unit and window does {board} cover?",
                "Read the counting basis for {board}, not the actual numbers.",
                "Tell me the reporting scope of {board}.",
            ),
            "{result.window}: {result.unit}.",
            board="{board}",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "margins": (direct_case, _margins),
    "overlaps": (direct_case, _overlaps),
    "placard": (direct_case, _placard),
    "coverage": (direct_case, _coverage),
    "basis": (direct_case, _basis),
}
