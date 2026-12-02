"""Summarize reserved intervals and conservative free runs in a toy ledger."""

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


def _merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _limits(lines):
    lower = sum(end - start for start, end in _merge((a, b) for a, b, _ in lines))
    upper = sum(end - start for start, end in _merge((a, c) for a, _, c in lines))
    return str(lower) if lower == upper else f"{lower}..{upper}"


def _available(span, lines):
    cursor = 0
    for start, end in _merge((a, c) for a, _, c in lines):
        if cursor < start:
            yield cursor, start
        cursor = end
    if cursor < span:
        yield cursor, span


def _runs(runs):
    return ", ".join(f"[{start},{end})" for start, end in runs) or "none"


def _records():
    rng = Random(441013)
    for ref in rng.sample(range(1000, 9900), 384):
        span = rng.randint(19, 49)
        a = rng.randrange(0, 6)
        b = a + rng.randint(2, 7)
        c = b + rng.choice((-2, 0, 3))
        d = rng.randint(c + 2, min(c + 6, span - 1))
        e = rng.randint(d - 1, span - 2)
        f = rng.randint(e + 1, span)
        # Each triplet is start, earliest end, latest end.
        uncertain_end = rng.randint(d, min(d + 5, span))
        lines = ((a, b, b), (c, d, uncertain_end), (e, f, f))
        copied_end = min(span, max(c + 1, d + rng.choice((0, 0, 0, -1, 1, 3))))
        receipt = (lines[0], (c, copied_end, max(copied_end, uncertain_end)), lines[2])
        yield str(ref), (span, lines, receipt)


RECORDS = dict(_records())


def source(ledger):
    span, lines, _ = RECORDS[ledger]
    return {
        "span": span,
        "lines": "; ".join(
            f"start {start}, end {early}"
            if early == late
            else f"start {start}, end {early}..{late}"
            for start, early, late in lines
        ),
    }


def reserved(ledger):
    return {"total": _limits(RECORDS[ledger][1])}


def gaps(ledger):
    span, lines, _ = RECORDS[ledger]
    return {"runs": _runs(_available(span, lines))}


def fit(ledger, width):
    span, lines, _ = RECORDS[ledger]
    return {
        "runs": _runs(
            (start, end)
            for start, end in _available(span, lines)
            if end - start >= int(width)
        )
    }


def audit(ledger, live_total):
    copied = _limits(RECORDS[ledger][2])
    return {
        "receipt_total": copied,
        "finding": "match" if copied == live_total else "mismatch",
    }


def cases(rng, count):
    for ledger in rng.choices(tuple(RECORDS), k=count):
        yield {"ledger": ledger, "width": str(rng.randint(2, 19))}


LEDGER = Parameter(("ledger", "clearance_ref"))
SCHEMA = Schema(
    id="campus_poster_corridor_clearance_union_ledger",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_reservations", "source_endpoints"),
            (
                "Read recorded endpoints and ledger span.",
                "Show raw bounds without merging reservations.",
            ),
            (LEDGER,),
        ),
        Tool(
            "reserved",
            ("reserved_union_length", "reserved_ticks"),
            (
                "Find min/max reserved union length.",
                "Count overlapping reservations once; keep total bounds.",
            ),
            (LEDGER,),
        ),
        Tool(
            "gaps",
            ("guaranteed_free_runs", "unreserved_segments"),
            (
                "List contiguous segments free even at latest ends.",
                "Return all guaranteed-free runs within the ledger.",
            ),
            (LEDGER,),
        ),
        Tool(
            "fit",
            ("free_runs_at_least", "filter_clear_runs"),
            (
                "Return guaranteed-free runs at least the given width.",
                "Find contiguous clear ledger runs meeting a minimum length.",
            ),
            (LEDGER, Parameter(("width", "min_ticks"))),
        ),
        Tool(
            "audit",
            ("compare_receipt_range", "audit_reserved_total"),
            (
                "Compare a live reserved total range with the receipt's.",
                "Check union-length bounds against independently entered endpoints.",
            ),
            (LEDGER, Parameter(("live_total", "primary_range"))),
        ),
    ),
    tasks=(
        Task(
            "reserved_total",
            (
                (
                    User(
                        (
                            "How many ticks does ledger {ledger} reserve in total? Count overlap once and give a range if needed.",
                            "For {ledger}, give the minimum and maximum union length allowed by the filed endpoints.",
                            "Total the reserved length on {ledger}, without double-counting or guessing an uncertain end.",
                        )
                    ),
                    Call("reserved", ledger="{ledger}"),
                    Assistant(("Reserved union length: {result.total} ticks.",)),
                ),
            ),
            cases,
        ),
        Task(
            "free_runs",
            (
                (
                    User(
                        (
                            "List every contiguous run that's definitely unreserved on {ledger}.",
                            "On ledger {ledger}, show all gaps that stay free even if uncertain ends extend as far as recorded.",
                            "Where are the reliably clear intervals on {ledger}? I need the runs, not their combined length.",
                        )
                    ),
                    Call("gaps", ledger="{ledger}"),
                    Assistant(("Guaranteed-free intervals: {result.runs}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "minimum_run",
            (
                (
                    User(
                        (
                            "Which guaranteed-free runs on {ledger} are at least {width} ticks wide?",
                            "For {ledger}, list only clear contiguous stretches of {width} ticks or longer, even at the latest possible ends.",
                            "Filter ledger {ledger} to definitely free runs with minimum width {width} ticks.",
                        )
                    ),
                    Call("fit", ledger="{ledger}", width="{width}"),
                    Assistant(
                        (
                            "Guaranteed-free runs of at least {width} ticks: {result.runs}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "receipt_check",
            (
                (
                    User(
                        (
                            "Compare the union length bounds on {ledger} with the independent receipt for it.",
                            "Does the separate receipt for {ledger} agree with the ledger on how much length is reserved?",
                            "Check the minimum and maximum reserved totals for {ledger} against the receipt's totals.",
                        )
                    ),
                    Call("reserved", save_as="live", ledger="{ledger}"),
                    Call("audit", ledger="{ledger}", live_total="{live.total}"),
                    Assistant(
                        (
                            "{result.finding}: ledger {live.total}, receipt {result.receipt_total} ticks.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "read_before_amendment",
            (
                (
                    User(
                        (
                            "Read the original reservation bounds and span on {ledger}. I don't have authority to amend it.",
                            "Show the raw ledger {ledger} lines and full span, but leave the uncertain ends alone for now.",
                            "Before a correction can be signed, I need the source endpoints and span for {ledger}; no changes.",
                        )
                    ),
                    Call("source", ledger="{ledger}"),
                    Assistant(
                        ("Span {result.span} ticks: {result.lines}. Ledger unchanged.",)
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "source": (direct_case, source),
    "reserved": (direct_case, reserved),
    "gaps": (direct_case, gaps),
    "fit": (direct_case, fit),
    "audit": (direct_case, audit),
}
