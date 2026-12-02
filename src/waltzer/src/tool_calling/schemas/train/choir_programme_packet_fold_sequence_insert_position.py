"""Index documented insert positions in fictional folded reading sequences."""

from functools import partial
from itertools import combinations
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _candidates(pair, views):
    linked = set(pair)
    return {
        (a, b) for view in views for a, b in zip(view, view[1:]) if {a, b} == linked
    }


def _fixtures():
    rng = Random(461957)
    ids = [rng.sample(range(1000, 9999), 1400) for _ in range(3)]
    for i, (insert, chart, audit) in enumerate(zip(*ids)):
        seq = tuple(
            rng.sample(
                ("Title", "Welcome", "Music", "Texts", "Credits", "Notes", "Roster"), 4
            )
        )
        mode = i % 7
        views = (seq,)
        if mode >= 3:
            # The same kind of chart supports zero, one, or two directed boundaries
            # depending on which pair the docket actually names.
            swap = rng.randrange(3)
            other = seq[:swap] + (seq[swap + 1], seq[swap]) + seq[swap + 2 :]
            views = tuple(rng.sample((seq, other), 2))
        needed = (1, 1, 0, 1, 1, 2, 0)[mode]
        pairs = [
            pair
            for pair in combinations(seq, 2)
            if len(_candidates(pair, views)) == needed
        ]
        docket = rng.sample(rng.choice(pairs), 2)
        candidates = _candidates(docket, views)
        slot = rng.randrange(3)
        seen = next(iter(candidates)) if needed == 1 else seq[slot : slot + 2]
        if mode in (1, 4):
            # The independent exemplar reports either a reversed or a different gap.
            alternatives = [pair for pair in zip(seq, seq[1:]) if pair != seen]
            seen = rng.choice([seen[::-1], *alternatives])
        old = rng.choice(("unplaced", f"{seq[0]} > {seq[1]}", f"{seq[2]} > {seq[3]}"))
        yield f"N{insert}", (f"F{chart}", f"A{audit}", docket, views, seen, old)


_INSERTS = dict(_fixtures())
_CHARTS = {chart: (views, audit) for chart, audit, _, views, _, _ in _INSERTS.values()}
_AUDITS = {
    audit: (insert, seen) for insert, (_, audit, _, _, seen, _) in _INSERTS.items()
}


def _docket(insert):
    chart, _, pair, _, _, _ = _INSERTS[insert]
    return {"panels": " / ".join(pair), "chart": chart}


def _chart(chart):
    views, audit = _CHARTS[chart]
    return {"orders": " or ".join(" > ".join(view) for view in views), "audit": audit}


def _audit(audit):
    insert, (left, right) = _AUDITS[audit]
    return {"insert": insert, "after": left, "before": right}


def _place(insert, after, before):
    _, audit, pair, views, _, _ = _INSERTS[insert]
    if _candidates(pair, views) != {(after, before)} or _audit(audit) != {
        "insert": insert,
        "after": after,
        "before": before,
    }:
        raise InvalidCombination("placement lacks a unique corroborated boundary")
    return {"indexed": f"{after} > {insert} > {before}"}


def _filed(insert):
    return {"saved": _INSERTS[insert][-1]}


def _cases(rng, count, *, branch=None):
    pool = []
    for insert, (chart, audit, pair, views, seen, _) in _INSERTS.items():
        candidates = _candidates(pair, views)
        if branch is None:
            pool.append(dict(insert=insert, chart=chart, audit=audit))
        else:
            outcome = (
                "nonadjacent"
                if not candidates
                else "ambiguous"
                if len(candidates) > 1
                else "verified"
                if seen in candidates
                else "disputed"
            )
            if branch == outcome:
                fields = dict(insert=insert, chart=chart, audit=audit)
                if len(candidates) == 1:
                    fields["left"], fields["right"] = next(iter(candidates))
                pool.append(fields)
    return rng.sample(pool, count)


INSERT = Parameter(("insert", "insert_ref"))
CHART = Parameter(("chart", "fold_map"))
AUDIT = Parameter(("audit", "exemplar_ref"))
DOCKET = Call("docket", insert="{insert}", save_as="docket")
CHART_READ = Call("chart", chart="{docket.chart}", save_as="chart_read")
AUDIT_READ = Call("audit", audit="{chart_read.audit}", save_as="seen")
PLACE = User(
    (
        "Index {insert} only if its docket panels have one ordered boundary on the folded chart and the separate exemplar confirms it.",
        "Record {insert}'s position only if its two docket panels have a unique direction and adjacency in the chart, backed by the independent exemplar.",
        "For {insert}, save a reading-sequence position only when the docket and chart leave one ordered gap and the exemplar shows the same gap.",
    )
)

SIMULATIONS = {
    "docket": (direct_case, _docket),
    "chart": (direct_case, _chart),
    "audit": (direct_case, _audit),
    "place": (direct_case, _place),
    "filed": (direct_case, _filed),
}

SCHEMA = Schema(
    "choir_programme_packet_fold_sequence_insert_position",
    (
        Tool(
            "docket",
            ("insert_docket", "read_named_panels"),
            (
                "Read the insert's unordered panel pair and chart ref.",
                "Read the catalogue note naming both neighboring panels.",
            ),
            (INSERT,),
        ),
        Tool(
            "chart",
            ("folded_reading_chart", "read_panel_sequence"),
            (
                "Read supported folded panel orders and exemplar ref.",
                "Read possible folded reading sequences, preserving direction uncertainty.",
            ),
            (CHART,),
        ),
        Tool(
            "audit",
            ("exemplar_boundary", "inspect_collated_insert"),
            (
                "Read independently observed preceding and following panels.",
                "Read the documented exemplar's ordered neighbors.",
            ),
            (AUDIT,),
        ),
        Tool(
            "place",
            ("index_insert_boundary", "save_panel_position"),
            (
                "Index a confirmed insert between the ordered panels.",
                "Save an evidenced position in the reading sequence.",
            ),
            (
                INSERT,
                Parameter(("after", "preceding_panel")),
                Parameter(("before", "following_panel")),
            ),
        ),
        Tool(
            "filed",
            ("saved_insert_position", "read_position_register"),
            (
                "Read the insert's previously indexed position.",
                "Read the stored boundary without recomputing it.",
            ),
            (INSERT,),
        ),
    ),
    (
        Task(
            "read_docket",
            (
                (
                    User(
                        (
                            "Which panels does {insert}'s docket name? Just the docket, not their order.",
                            "Show the unordered panel references for {insert}.",
                            "For {insert}, read the two panels named in the catalogue note.",
                        )
                    ),
                    DOCKET,
                    Assistant(("Docket panels, unordered: {docket.panels}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_chart",
            (
                (
                    User(
                        (
                            "What folded reading orders does chart {chart} support? Keep any uncertainty visible.",
                            "Read the panel sequence possibilities on {chart}; don't index any insert.",
                            "List the supported panel orders on folded chart {chart} without choosing between alternatives.",
                        )
                    ),
                    Call("chart", chart="{chart}"),
                    Assistant(("Supported orders: {result.orders}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exemplar",
            (
                (
                    User(
                        (
                            "What ordered neighbors did the collator record on exemplar {audit}?",
                            "Read the documented insert boundary in exemplar {audit}, not the chart.",
                            "For {audit}, give the insert and its preceding and following panels from the exemplar alone.",
                        )
                    ),
                    Call("audit", audit="{audit}"),
                    Assistant(
                        (
                            "Exemplar order: {result.after} > {result.insert} > {result.before}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_register",
            (
                (
                    User(
                        (
                            "What's already indexed for {insert}? Don't resolve it again.",
                            "Look up the recorded boundary for {insert} without editing it.",
                            "Show the previously saved position of {insert}, if any.",
                        )
                    ),
                    Call("filed", insert="{insert}"),
                    Assistant(("Saved position: {result.saved}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "index_supported",
            (
                (
                    PLACE,
                    DOCKET,
                    CHART_READ,
                    AUDIT_READ,
                    Call(
                        "place",
                        insert="{insert}",
                        after="{seen.after}",
                        before="{seen.before}",
                    ),
                    Assistant(
                        ("The chart and exemplar agree. Indexed {result.indexed}.",)
                    ),
                ),
            ),
            partial(_cases, branch="verified"),
        ),
        Task(
            "hold_exemplar_dispute",
            (
                (
                    PLACE,
                    DOCKET,
                    CHART_READ,
                    AUDIT_READ,
                    Assistant(
                        (
                            "Nothing indexed: the chart gives {left} > {right}, but the exemplar gives {seen.after} > {seen.before}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="disputed"),
        ),
        Task(
            "hold_ambiguous_direction",
            (
                (
                    PLACE,
                    DOCKET,
                    CHART_READ,
                    Assistant(
                        (
                            "Nothing indexed: the chart allows the docket pair {docket.panels} in both directions.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="ambiguous"),
        ),
        Task(
            "hold_nonadjacent_panels",
            (
                (
                    PLACE,
                    DOCKET,
                    CHART_READ,
                    Assistant(
                        (
                            "Nothing indexed: no supported chart order puts {docket.panels} next to each other.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="nonadjacent"),
        ),
    ),
    offer_all_tools=True,
)
