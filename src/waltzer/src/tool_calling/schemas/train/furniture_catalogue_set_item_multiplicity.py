"""Separate seller set quantities from distinct physical pieces in catalogue records."""

from itertools import combinations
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
    rng = Random(538)
    ids = iter(rng.sample(range(10000, 99999), 800))
    for _ in range(400):
        lot, survey = (str(next(ids)) for _ in range(2))
        seller, archive = (rng.randint(2, 4) for _ in range(2))
        confirmed_count = rng.randint(0, min(seller, archive) - 1)
        seller_ids = rng.sample(tuple("ABCDEFGH"), seller)
        archive_ids = rng.sample(tuple("JKLMNOPQ"), archive)
        confirmed = tuple(
            zip(seller_ids[:confirmed_count], archive_ids[:confirmed_count])
        )
        possible = tuple(
            (a, b)
            for a in seller_ids[confirmed_count:]
            for b in archive_ids[confirmed_count:]
            if rng.random() < 0.30
        )
        sets, per_set = rng.randint(1, 4), rng.randint(2, 6)
        unique_frames = rng.randint(2, 8)
        repeated = rng.randint(0, 4)
        # An inventory sweep counts physical tags, independent of artifact matching.
        # Its stated completeness is independent of how many tags were read.
        sweep = rng.randint(max(seller, archive) - 1, seller + archive)
        complete = rng.choice((True, True, True, False))
        yield (
            lot,
            (
                survey,
                seller,
                archive,
                confirmed,
                possible,
                sets,
                per_set,
                unique_frames,
                repeated,
            ),
            (
                sweep,
                complete,
            ),
        )


_LOTS, _SURVEYS = {}, {}
for _lot, _row, _sweep in _fixtures():
    _LOTS[_lot] = _row
    _SURVEYS[_row[0]] = _sweep


def _max_overlap(links):
    # An item can be the same as at most one item in the other register.
    for size in range(
        min(len({a for a, _ in links}), len({b for _, b in links})), 0, -1
    ):
        for matching in combinations(links, size):
            if len({a for a, _ in matching}) == len({b for _, b in matching}) == size:
                return size
    return 0


def _count(lot):
    survey, seller, archive, confirmed, possible, sets, _, _, _ = _LOTS[lot]
    upper = seller + archive - len(confirmed)
    return {
        "sets": sets,
        "lower": upper - _max_overlap(possible),
        "upper": upper,
        "survey": survey,
    }


def _links(lot):
    _, _, _, confirmed, possible, _, _, _, _ = _LOTS[lot]

    def pairs(rows):
        return ", ".join(f"{a}/{b}" for a, b in rows) or "none"

    return (
        f"proven same piece: {pairs(confirmed)}; possible same piece: {pairs(possible)}"
    )


def _sets(lot):
    _, _, _, _, _, sets, per_set, _, _ = _LOTS[lot]
    return f"{sets} offered set(s), advertised as {per_set} pieces per set"


def _frames(lot):
    _, _, _, _, _, _, _, unique, repeated = _LOTS[lot]
    return f"{unique + repeated} image appearances; {unique} distinct frames"


def _verify(survey, lower, upper):
    observed, complete = _SURVEYS[survey]
    if not complete:
        verdict = (
            "exceeds the catalogue upper bound"
            if observed > int(upper)
            else "cannot verify the interval"
        )
        return f"partial tag sweep found at least {observed}; {verdict}"
    verdict = (
        "within catalogue bounds"
        if int(lower) <= observed <= int(upper)
        else "outside catalogue bounds"
    )
    return f"complete tag sweep counted {observed}; {verdict}"


def _cases(rng, count):
    for lot in rng.sample(tuple(_LOTS), count):
        yield {"lot": lot}


def _task(name, prompts, calls, reply):
    return Task(name, ((User(prompts), *calls, Assistant((reply,))),), _cases)


_LOT = Parameter(("lot", "listing_ref"))
_COUNT = Call("count", lot="{lot}", save_as="bounds")
_SUMMARY = "Seller set count: {bounds.sets}. Distinct piece bounds: {bounds.lower} to {bounds.upper}."

SCHEMA = Schema(
    "furniture_catalogue_set_item_multiplicity",
    (
        Tool(
            "count",
            ("reconcile_lot_counts", "bound_distinct_pieces"),
            (
                "Report offered sets separately from piece bounds across overlapping item records.",
                "Count sets as advertised and bound physical pieces using confirmed and possible overlaps.",
            ),
            (_LOT,),
        ),
        Tool(
            "links",
            ("inspect_item_overlap", "read_duplicate_links"),
            (
                "List confirmed and unresolved item correspondences across registers.",
                "Show which seller and archive item records might describe the same piece.",
            ),
            (_LOT,),
        ),
        Tool(
            "sets",
            ("read_set_statement", "seller_bundle_quantity"),
            (
                "Read advertised set quantity and pieces per set, without reconciliation.",
                "Transcribe the seller's stated set makeup.",
            ),
            (_LOT,),
        ),
        Tool(
            "frames",
            ("count_photo_appearances", "inspect_frame_reuse"),
            (
                "Count image appearances and unique frames, not physical pieces.",
                "Summarize catalogue image reuse without interpreting the objects shown.",
            ),
            (_LOT,),
        ),
        Tool(
            "verify",
            ("check_piece_bounds", "verify_tag_sweep"),
            (
                "Compare independently counted physical tags against catalogue bounds using the reconciliation's survey ref.",
                "Check piece intervals against a separate tag sweep, respecting incomplete surveys.",
            ),
            (
                Parameter(("survey", "sweep_ref")),
                Parameter(("lower", "min_pieces")),
                Parameter(("upper", "max_pieces")),
            ),
        ),
    ),
    (
        _task(
            "report_piece_interval",
            (
                "How many sets are offered in {lot}, and what's the fewest and most distinct pieces the records could cover?",
                "For lot {lot}, give the advertised set count and bound actual pieces across both registers. Ignore photo totals.",
                "Reconcile {lot} for me: sets advertised versus the minimum and maximum number of unique pieces represented.",
            ),
            (_COUNT,),
            _SUMMARY,
        ),
        _task(
            "verify_piece_interval",
            (
                "Get the set count and distinct piece range for {lot}, then check the range against the independent tag sweep.",
                "For {lot}, reconcile the catalogue counts first. Then tell me whether the physical tag tally supports that range.",
                "Report sets and bounded piece counts for {lot}; don't call them verified until you've compared the separate survey.",
            ),
            (
                _COUNT,
                Call(
                    "verify",
                    survey="{bounds.survey}",
                    lower="{bounds.lower}",
                    upper="{bounds.upper}",
                ),
            ),
            _SUMMARY + " Independent check: {result}.",
        ),
        _task(
            "inspect_before_merging",
            (
                "I haven't approved any merges in {lot}. Show which overlaps are proven and which are only candidates.",
                "Just inspect {lot}: which cross-register links actually identify the same item, and which might?",
                "For {lot}, give me the confirmed and tentative item links, no merge and no inferred exact total.",
            ),
            (Call("links", lot="{lot}"),),
            "Item links: {result}. No records merged.",
        ),
        _task(
            "read_offered_set_makeup",
            (
                "What set quantity and pieces per set did the seller advertise for {lot}? Just the listing.",
                "Read the bundle wording for {lot}: how many sets on offer, and how many pieces in each?",
                "I'm quoting the seller's set count and set size for {lot}; don't substitute an inventory total.",
            ),
            (Call("sets", lot="{lot}"),),
            "The seller states {result}.",
        ),
        _task(
            "count_frame_reuse",
            (
                "For lot {lot}, count all photo appearances and then distinct frames; these aren't item counts.",
                "How many times do photos appear in {lot}, and how many underlying frames are there?",
                "Check image reuse for {lot}: I need the appearance total and unique frame total, not furniture quantities.",
            ),
            (Call("frames", lot="{lot}"),),
            "Images only: {result}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolver)
    for tool, resolver in (
        ("count", _count),
        ("links", _links),
        ("sets", _sets),
        ("frames", _frames),
        ("verify", _verify),
    )
}
