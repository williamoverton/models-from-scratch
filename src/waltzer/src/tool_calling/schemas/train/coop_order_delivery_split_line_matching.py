"""Find sharp line-level allocation bounds from case-level receipt evidence."""

import random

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
    rng = random.Random(9426)
    deliveries, line_sets, manifests, scans, recounts = {}, {}, {}, {}, {}
    items = ("navy beans", "maple syrup", "corn meal", "plum jam", "toasted oats")
    for ids in zip(*(rng.sample(range(10000, 99999), 240) for _ in range(5))):
        delivery, lines, manifest, scan, recount = (
            f"{p}-{key}" for p, key in zip("DLMSR", ids)
        )
        first, second = map(str, sorted(rng.sample(range(10, 90), 2)))
        cap_a, cap_b = rng.randint(8, 24), rng.randint(8, 24)
        fixed_a, fixed_b = rng.randint(2, cap_a), rng.randint(2, cap_b)
        free = cap_a + cap_b - fixed_a - fixed_b
        shared = rng.choice((0, free, rng.randint(0, free), free + rng.randint(1, 5)))
        batch_a, batch_b, batch_shared = rng.sample(range(10, 99), 3)
        rows = [(batch_a, first, fixed_a), (batch_b, second, fixed_b)]
        if shared:
            rows.append((batch_shared, "either", shared))
        replay = rng.choice(("none", "none", "exact", "conflict"))
        if replay == "exact":
            rows.append(rng.choice(rows))
        elif replay == "conflict":
            batch, line, units = rng.choice(rows)
            if rng.choice((True, False)):
                line = rng.choice(
                    [other for other in (first, second, "either") if other != line]
                )
            else:
                units += rng.randint(1, 4)
            rows.append((batch, line, units))
        rng.shuffle(rows)
        physical = fixed_a + fixed_b + shared
        deliveries[delivery] = {"lines": lines, "manifest": manifest, "scan": scan}
        line_sets[lines] = {
            "item": rng.choice(items),
            "first": first,
            "second": second,
            "open_first": cap_a,
            "open_second": cap_b,
        }
        manifests[manifest] = tuple(rows)
        scans[scan] = {"count": physical, "recount": recount}
        recounts[recount] = physical + rng.choice((0, 0, 0, -2, -1, 1, 2))
    return deliveries, line_sets, manifests, scans, recounts


_DELIVERIES, _LINE_SETS, _MANIFESTS, _SCANS, _RECOUNTS = _fixtures()


def _intake(delivery):
    return _DELIVERIES[delivery]


def _lines(lines):
    return _LINE_SETS[lines]


def _manifest(manifest):
    rows = "; ".join(
        f"{batch}/{line}/{units}" for batch, line, units in _MANIFESTS[manifest]
    )
    return {
        "rows": rows,
        "rule": "Rows are batch/line/units. Count a batch once. Conflicting rows need review. Either-line units may split.",
    }


def _scan(scan):
    return _SCANS[scan]


def _recount(recount):
    return {"count": _RECOUNTS[recount]}


def _allocation(lines, rows):
    first, second = lines["first"], lines["second"]
    caps = {first: lines["open_first"], second: lines["open_second"]}
    quantities = {first: 0, second: 0, "either": 0}
    unique = {}
    for batch, line, units in rows:
        if batch in unique and unique[batch] != (line, units):
            return f"Batch {batch} has conflicting records. No verified allocation bounds; reconcile the manifest first."
        unique[batch] = (line, units)
    for line, units in unique.values():
        quantities[line] += units
    shared = quantities["either"]
    spare = {line: caps[line] - quantities[line] for line in caps}
    if min(spare.values()) < 0 or shared > sum(spare.values()):
        return f"The {sum(quantities.values())} unique units cannot all fit the documented lines. No feasible allocation under the open limits."
    bounds = []
    ambiguous = False
    for line, other in ((first, second), (second, first)):
        fixed = quantities[line]
        low = fixed + max(0, shared - spare[other])
        high = fixed + min(shared, spare[line])
        ambiguous |= low != high
        bounds.append(
            f"line {line}: {low}" if low == high else f"line {line}: {low}–{high}"
        )
    joint = " The two quantities must sum to the stated total." if ambiguous else ""
    return (
        f"{sum(quantities.values())} unique units; " + "; ".join(bounds) + "." + joint
    )


def _cases(rng, count):
    for delivery in rng.sample(tuple(_DELIVERIES), count):
        refs = _DELIVERIES[delivery]
        scan = _SCANS[refs["scan"]]
        recount = _RECOUNTS[scan["recount"]]
        verdict = (
            "The totals agree, but that doesn't prove the line split."
            if recount == scan["count"]
            else "The totals disagree; the physical count isn't verified."
        )
        yield {
            "delivery": delivery,
            **refs,
            "verdict": verdict,
            "allocation": _allocation(
                _LINE_SETS[refs["lines"]], _MANIFESTS[refs["manifest"]]
            ),
        }


DELIVERY = Parameter(("delivery", "intake_ref"))
LINES = Parameter(("lines", "order_line_set"))
MANIFEST = Parameter(("manifest", "batch_sheet"))
SCAN = Parameter(("scan", "dock_scan"))
RECOUNT = Parameter(("recount", "floor_count"))

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "lines": (direct_case, _lines),
    "manifest": (direct_case, _manifest),
    "scan": (direct_case, _scan),
    "recount": (direct_case, _recount),
}

SCHEMA = Schema(
    "coop_order_delivery_split_line_matching",
    (
        Tool(
            "intake",
            ("read_delivery_intake", "get_receipt_refs"),
            (
                "Find a delivery's line and batch records.",
                "Read the receiving index for a delivery.",
            ),
            (DELIVERY,),
        ),
        Tool(
            "lines",
            ("read_open_lines", "get_line_limits"),
            (
                "Read line IDs and remaining capacities.",
                "Find open units on each order line.",
            ),
            (LINES,),
        ),
        Tool(
            "manifest",
            ("read_batch_sheet", "get_receipt_labels"),
            (
                "Read batch quantities and documented line labels.",
                "Find the batch manifest and allocation rules.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "scan",
            ("read_scan_total", "get_dock_measurement"),
            (
                "Read a scanner's physical total and recount ref.",
                "Find the dock count before assigning lines.",
            ),
            (SCAN,),
        ),
        Tool(
            "recount",
            ("read_floor_count", "get_independent_total"),
            (
                "Read the independent manual total.",
                "Find the physical quantity from a separate floor count.",
            ),
            (RECOUNT,),
        ),
    ),
    (
        Task(
            "allocate",
            (
                (
                    User(
                        (
                            "For {delivery}, give the tightest possible received-unit bounds by order line. Count each batch once and flag conflicts. Don't assign anything in the ledger.",
                            "Reconcile the batches for {delivery} to open lines. What's the exact split or each line's minimum and maximum if it isn't unique?",
                            "Work out how much of {delivery} could go to each line within its open quantity. Flag any contradictory evidence instead of guessing.",
                        )
                    ),
                    Call("intake", delivery="{delivery}", save_as="refs"),
                    Call("lines", lines="{refs.lines}", save_as="limits"),
                    Call("manifest", manifest="{refs.manifest}"),
                    Assistant(("{allocation}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "line_capacity",
            (
                (
                    User(
                        (
                            "How many units are open on each of the lines in {lines}? No receipt allocation.",
                            "Read the line IDs and open quantities on {lines} for me.",
                            "Before matching any batches, what's the remaining capacity per line in {lines}?",
                        )
                    ),
                    Call("lines", lines="{lines}"),
                    Assistant(
                        (
                            "For {result.item}, line {result.first} has {result.open_first} open units and line {result.second} has {result.open_second}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "batch_evidence",
            (
                (
                    User(
                        (
                            "Transcribe batch IDs, line labels and counts exactly as listed on {manifest}.",
                            "Show the raw entries from {manifest}, including any repeats. Don't resolve the split.",
                            "What line labels and unit counts are written against each batch on {manifest}? I need the source rows.",
                        )
                    ),
                    Call("manifest", manifest="{manifest}"),
                    Assistant(("Batch / line / units: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "linked_records",
            (
                (
                    User(
                        (
                            "Which line set, batch manifest and scanner record belong to {delivery}? References only.",
                            "Pull the receiving document links for {delivery} without reading the counts.",
                            "I need the source record IDs for {delivery}: open lines, batch sheet and scan.",
                        )
                    ),
                    Call("intake", delivery="{delivery}"),
                    Assistant(
                        (
                            "Line set {result.lines}; batch manifest {result.manifest}; scanner record {result.scan}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_total",
            (
                (
                    User(
                        (
                            "Compare the physical total on {scan} with its linked floor recount, not the line assignments.",
                            "Does the independent head count agree with dock scan {scan}?",
                            "Cross-check {scan} against its separate physical recount; don't change the record.",
                        )
                    ),
                    Call("scan", scan="{scan}", save_as="dock"),
                    Call("recount", recount="{dock.recount}", save_as="floor"),
                    Assistant(
                        (
                            "Scanner: {dock.count} units. Floor count: {floor.count}. {verdict}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
