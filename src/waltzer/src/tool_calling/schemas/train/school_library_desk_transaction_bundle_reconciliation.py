"""Reconcile slip bundles in both visit units and individual item units."""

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


def _bundles():
    rng = random.Random(19483)
    for ref in rng.sample(range(0x1000, 0x10000), 120):
        visits = rng.sample(range(10, 100), rng.randint(2, 4))
        copies = rng.sample(range(100, 900), len(visits) + 1)
        title = rng.choice(("Atlas", "Birds", "Comets", "Patterns"))
        pair = [(visits[0], copies[0], title), (visits[0], copies[1], title)]
        rows = pair + [
            (visit, copy, rng.choice(("Maps", "Rivers", "Music")))
            for visit, copy in zip(visits[1:], copies[2:], strict=True)
        ]
        rows.extend(rng.choices(rows, k=rng.randint(1, 2)))
        rng.shuffle(rows)
        # The register is a separate count; a slip rescan never changes it.
        register = (
            len(visits) + rng.choice((0, 0, 1)),
            len(copies) + rng.choice((-1, 0, 0, 1)),
        )
        yield f"{ref:04x}", (rows, pair, register, f"{rng.getrandbits(24):06x}")


BUNDLES = dict(_bundles())


def _paper(bundle):
    rows, _, _, scan = BUNDLES[bundle]
    lines = "; ".join(f"{visit}/{copy} {title}" for visit, copy, title in rows)
    return {"scan": scan, "lines": lines}


def _count(bundle, scan):
    rows, _, _, filed_scan = BUNDLES[bundle]
    if scan != filed_scan:
        return {"error": "scan does not match bundle"}
    visits = {visit for visit, _, _ in rows}
    items = {(visit, copy) for visit, copy, _ in rows}
    return {
        "visits": len(visits),
        "items": len(items),
        "repeats": len(rows) - len(items),
    }


def _register(bundle):
    visits, items = BUNDLES[bundle][2]
    return {"visits": visits, "items": items}


def _compare_lines(bundle, lines):
    rows = BUNDLES[bundle][0]
    try:
        left, right = map(int, lines.split("/"))
    except ValueError:
        return {"error": "expected two slash-separated line numbers"}
    if not (1 <= left <= len(rows) and 1 <= right <= len(rows)):
        return {"error": f"line numbers must be between 1 and {len(rows)}"}
    first, second = rows[left - 1], rows[right - 1]
    visit, copy, title = first
    other_visit, other_copy, _ = second
    return {
        "title": title,
        "visits": f"{visit}/{other_visit}",
        "copies": f"{copy}/{other_copy}",
        "relation": "repeat scan"
        if (visit, copy) == (other_visit, other_copy)
        else "distinct transactions",
    }


def _cover(bundle):
    rows = BUNDLES[bundle][0]
    return {"paper_lines": len(rows), "columns": "visit, copy, title"}


def _cases(rng, count):
    keys = tuple(BUNDLES)
    for _ in range(count):
        bundle = rng.choice(keys)
        rows, pair, _, scan = BUNDLES[bundle]
        parsed = _count(bundle, scan)
        register = _register(bundle)
        distinct = f"{rows.index(pair[0]) + 1}/{rows.index(pair[1]) + 1}"
        repeats = [
            (i + 1, j + 1)
            for i, row in enumerate(rows)
            for j in range(i + 1, len(rows))
            if rows[j] == row
        ]
        i, j = rng.choice(repeats)
        # Either line pair can be put forward as a suspected duplicate.
        lines = rng.choice((distinct, f"{i}/{j}"))
        relation = _compare_lines(bundle, lines)["relation"]
        yield {
            "bundle": bundle,
            "lines": lines,
            "line_note": "Count that pair once; don't delete either line."
            if relation == "repeat scan"
            else "Keep both copies.",
            "visit_check": "agrees"
            if parsed["visits"] == register["visits"]
            else "differs",
            "item_check": "agrees"
            if parsed["items"] == register["items"]
            else "differs",
        }


BUNDLE = Parameter(("bundle", "packet_ref"))
PAPER = Call("paper", bundle="{bundle}", save_as="paper")
COUNT = Call("count", bundle="{bundle}", scan="{paper.scan}", save_as="counts")
REGISTER = Call("register", bundle="{bundle}", save_as="register")
SCHEMA = Schema(
    "school_library_desk_transaction_bundle_reconciliation",
    (
        Tool(
            "paper",
            ("read_slip_lines", "slip_scan"),
            (
                "Read scan ID and raw visit/copy lines.",
                "Fetch transaction lines in scan order.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "count",
            ("count_slip_units", "normalise_scan"),
            (
                "Count unique visits and visit/copy pairs from a selected scan.",
                "Deduplicate scan lines for visit and item totals.",
            ),
            (BUNDLE, Parameter(("scan", "scan_id"))),
        ),
        Tool(
            "register",
            ("read_register_counts", "desk_register"),
            (
                "Read separately kept visit and item totals.",
                "Fetch the independent register totals.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "lines",
            ("compare_slip_lines", "check_two_rows"),
            (
                "Compare visit/copy IDs for two slash-separated line numbers.",
                "Check whether numbered scan lines are the same transaction.",
            ),
            (BUNDLE, Parameter(("lines", "row_pair"))),
        ),
        Tool(
            "cover",
            ("read_bundle_cover", "slip_manifest"),
            (
                "Read the physical line count and column labels.",
                "Fetch packet cover metadata, not transaction totals.",
            ),
            (BUNDLE,),
        ),
    ),
    (
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "Reconcile bundle {bundle} to the desk register in both visit and item units. Repeated scan lines count once.",
                            "Check {bundle} against the register. Compare visits separately from physical items; don't merge distinct copies.",
                            "How do the deduplicated slip totals for {bundle} compare with the independent register? Give both units.",
                        )
                    ),
                    PAPER,
                    COUNT,
                    REGISTER,
                    Assistant(
                        (
                            "Slip vs register: visits {counts.visits}/{register.visits} ({visit_check}); items {counts.items}/{register.items} ({item_check}). Repeated lines ignored: {counts.repeats}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "suspect_lines",
            (
                (
                    User(
                        (
                            "I suspect scan lines {lines} in {bundle} are duplicates. Check before changing anything.",
                            "For {bundle}, compare the visit and copy on lines {lines}. Do both count?",
                            "Do the two lines {lines} in bundle {bundle} represent one item transaction or two? Don't alter the slip.",
                        )
                    ),
                    Call("lines", bundle="{bundle}", lines="{lines}"),
                    Assistant(
                        (
                            "Visits {result.visits}, copies {result.copies}: {result.relation}. {line_note}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_slip",
            (
                (
                    User(
                        (
                            "Show {bundle}'s raw slip lines, including repeats.",
                            "Transcribe the line sequence from packet {bundle}, before deduplication.",
                            "What does the paper scan for {bundle} show in visit/copy/title order? Keep the original rows.",
                        )
                    ),
                    PAPER,
                    Assistant(("Scan {paper.scan}: {paper.lines}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "register_only",
            (
                (
                    User(
                        (
                            "What visit and item totals does the register already show for {bundle}?",
                            "Read the register for {bundle}; skip the slips for now.",
                            "Give the filed desk register totals for {bundle}, not a recomputed count.",
                        )
                    ),
                    REGISTER,
                    Assistant(
                        (
                            "The register records {register.visits} visits and {register.items} items.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cover_only",
            (
                (
                    User(
                        (
                            "How many paper lines are in {bundle}, including repeats? I need the cover count, not totals.",
                            "Give me the packet cover's line count and headings for {bundle}.",
                            "What does {bundle}'s cover say about the layout and raw number of rows?",
                        )
                    ),
                    Call("cover", bundle="{bundle}"),
                    Assistant(
                        (
                            "The cover lists {result.paper_lines} lines; columns: {result.columns}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "paper": (direct_case, _paper),
    "count": (direct_case, _count),
    "register": (direct_case, _register),
    "lines": (direct_case, _compare_lines),
    "cover": (direct_case, _cover),
}
