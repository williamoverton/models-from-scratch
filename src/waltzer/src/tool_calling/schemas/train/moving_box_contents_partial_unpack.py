"""Compare exact snapshot records without treating ranges as exact counts."""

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

ITEMS = (
    "mugs",
    "coasters",
    "buttons",
    "felt pads",
    "binder clips",
    "beads",
    "napkins",
    "envelopes",
)


def _fixtures():
    rng = Random(7327)
    modes = [
        mode
        for mode in ("exact", "bounded", "conflict", "units", "ambiguous")
        for _ in range(384)
    ]
    rng.shuffle(modes)
    pairs = rng.sample(range(1000, 9999), len(modes))
    keys = iter(rng.sample(range(10000, 99999), 3 * len(modes)))
    visits, snapshots, tallies = {}, {}, {}
    for mode, number in zip(modes, pairs, strict=True):
        visit = f"V{number}"
        prior, post, alternate = (f"S{next(keys)}" for _ in range(3))
        item = rng.choice(ITEMS)
        remaining = rng.randint(7, 25)
        removed = rng.randint(4, 13)
        before_low = remaining + removed
        before_high = before_low + (rng.randint(1, 5) if mode == "bounded" else 0)
        after_high = remaining + (rng.randint(1, 3) if mode == "bounded" else 0)
        after_unit = "packs" if mode == "units" else "pieces"
        sources = rng.sample(
            ("scan sheet", "paper ledger", "photo count", "inventory card"), 3
        )
        snapshots[prior] = (before_low, before_high, "pieces", sources[0])
        snapshots[post] = (remaining, after_high, after_unit, sources[1])
        alternate_count = remaining + rng.choice((-2, -1, 1, 2))
        snapshots[alternate] = (alternate_count, alternate_count, "pieces", sources[2])
        low, high = before_low - after_high, before_high - remaining
        # The hand tally is a separate observation. Compatibility is not identity.
        tallies[visit] = {
            "count": high + rng.randint(1, 4)
            if mode == "conflict"
            else rng.randint(low, high),
            "unit": "pieces",
        }
        candidates = [post, alternate]
        rng.shuffle(candidates)
        visits[visit] = (
            mode,
            item,
            prior,
            post,
            candidates,
            low,
            high,
            rng.choice(("evening sheet", "morning sheet", "weekend sheet")),
        )
    return visits, snapshots, tallies


VISITS, SNAPSHOTS, TALLIES = _fixtures()


def _pair(visit):
    mode, _, prior, post, candidates, *_ = VISITS[visit]
    if mode == "ambiguous":
        return {"before": prior, "after_candidates": candidates}
    return {"before": prior, "after": post}


def _snapshot(snapshot):
    low, high, unit, _ = SNAPSHOTS[snapshot]
    return {"qty": str(low) if low == high else f"{low}–{high}", "unit": unit}


def _tally(visit):
    return TALLIES[visit]


def _source(snapshot):
    return {"source": SNAPSHOTS[snapshot][3]}


def _coverage(visit):
    return {"filing": VISITS[visit][-1]}


def _cases(rng, count, mode=None):
    pool = [visit for visit, row in VISITS.items() if mode is None or row[0] == mode]
    for visit in rng.sample(pool, count):
        kind, item, prior, post, candidates, low, high, _ = VISITS[visit]
        yield {
            "visit": visit,
            "item": item,
            "snapshot": rng.choice((prior, post)),
            "difference": str(low) if low == high else f"{low}–{high}",
            "after_choices": " or ".join(candidates),
            "pair_report": f"{prior} then {post}"
            if kind != "ambiguous"
            else f"{prior} then either {' or '.join(candidates)}",
        }


VISIT = Parameter(("visit", "unpack_ref"))
SNAP = Parameter(("snapshot", "snapshot_key"))
PAIR = Call("pair", visit="{visit}", save_as="pairing")
READ_PAIR = (
    PAIR,
    Call("snapshot", snapshot="{pairing.before}", save_as="prior"),
    Call("snapshot", snapshot="{pairing.after}", save_as="post"),
    Call("tally", visit="{visit}", save_as="hand"),
)
REMOVED = User(
    (
        "How many {item} were net removed at {visit}? If the before/after pair is unique, read both counts and compare the separate hand tally.",
        "For {visit}, bound the drop in {item} from the exact snapshots if there's one pair. Check it against the independent tally.",
        "Find the recorded net decrease for {item} at {visit}. Only with unambiguous snapshots, use both and cross-check the hand count.",
    )
)

SCHEMA = Schema(
    "moving_box_contents_partial_unpack",
    (
        Tool(
            "pair",
            ("unpack_snapshot_pair", "find_count_pair"),
            (
                "Find candidate before/after snapshot keys.",
                "Read the snapshot cross-reference for a visit.",
            ),
            (VISIT,),
        ),
        Tool(
            "snapshot",
            ("snapshot_item_count", "read_count_snapshot"),
            (
                "Read the quantity or interval and unit by snapshot key.",
                "Read the item count as recorded in one snapshot.",
            ),
            (SNAP,),
        ),
        Tool(
            "tally",
            ("net_removal_tally", "handcount_for_visit"),
            (
                "Read the independently recorded net removal tally.",
                "Get the separate hand count of net removals.",
            ),
            (VISIT,),
        ),
        Tool(
            "source",
            ("snapshot_count_source", "count_provenance"),
            (
                "Identify the original medium of a count record.",
                "Read the provenance of a snapshot count.",
            ),
            (SNAP,),
        ),
        Tool(
            "coverage",
            ("unpack_filing_note", "visit_sheet_name"),
            (
                "Read the filing sheet name for an unpack visit.",
                "Get the sheet under which the visit was filed.",
            ),
            (VISIT,),
        ),
    ),
    (
        Task(
            "find_snapshots",
            (
                (
                    User(
                        (
                            "Which snapshots are linked to {visit}?",
                            "Read just the before/after references for {visit}.",
                            "Look up the candidate snapshot pair for {visit}.",
                        )
                    ),
                    PAIR,
                    Assistant(("Snapshot references: {pair_report}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_count",
            (
                (
                    User(
                        (
                            "Read the count in snapshot {snapshot}.",
                            "What quantity and unit does {snapshot} record?",
                            "Show only the count from {snapshot}.",
                        )
                    ),
                    Call("snapshot", snapshot="{snapshot}"),
                    Assistant(("{snapshot} records {result.qty} {result.unit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_tally",
            (
                (
                    User(
                        (
                            "What did the hand count record for {visit}?",
                            "Read just the net removal tally for {visit}.",
                            "Give me the separately tallied count at {visit}; don't compare snapshots.",
                        )
                    ),
                    Call("tally", visit="{visit}"),
                    Assistant(
                        (
                            "The hand tally records {result.count} {result.unit} net removed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_source",
            (
                (
                    User(
                        (
                            "What kind of record supplied snapshot {snapshot}?",
                            "Read the count provenance for {snapshot}.",
                            "Tell me the source medium for {snapshot}, not the quantity.",
                        )
                    ),
                    Call("source", snapshot="{snapshot}"),
                    Assistant(("The count came from a {result.source}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_filing",
            (
                (
                    User(
                        (
                            "Which sheet was visit {visit} filed under?",
                            "Read the filing note for {visit}.",
                            "I need the sheet name for {visit}, not its counts.",
                        )
                    ),
                    Call("coverage", visit="{visit}"),
                    Assistant(("It's filed under {result.filing}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_removal",
            (
                (
                    REMOVED,
                    *READ_PAIR,
                    Assistant(
                        (
                            "Net removed: {difference} pieces ({prior.qty} before, {post.qty} after). The independent tally agrees.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="exact"),
        ),
        Task(
            "bounded_removal",
            (
                (
                    REMOVED,
                    *READ_PAIR,
                    Assistant(
                        (
                            "The snapshots bound net removal to {difference} pieces. The hand tally of {hand.count} fits that range but the snapshot count isn't exact.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="bounded"),
        ),
        Task(
            "conflicting_tally",
            (
                (
                    REMOVED,
                    *READ_PAIR,
                    Assistant(
                        (
                            "The snapshots imply {difference} pieces net removed; the hand tally says {hand.count}. I can't corroborate the snapshot difference.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="conflict"),
        ),
        Task(
            "incompatible_units",
            (
                (
                    REMOVED,
                    *READ_PAIR,
                    Assistant(
                        (
                            "The before count is in {prior.unit}, the after count in {post.unit}. Without a conversion I can't compute a comparable difference or validate the tally.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="units"),
        ),
        Task(
            "ambiguous_pair",
            (
                (
                    REMOVED,
                    PAIR,
                    Assistant(
                        (
                            "The after snapshot could be {after_choices}. I didn't choose one or calculate a difference.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="ambiguous"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pair": (direct_case, _pair),
    "snapshot": (direct_case, _snapshot),
    "tally": (direct_case, _tally),
    "source": (direct_case, _source),
    "coverage": (direct_case, _coverage),
}
