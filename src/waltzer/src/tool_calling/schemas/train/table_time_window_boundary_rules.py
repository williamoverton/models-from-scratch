"""Filter fixture timestamps with explicit boundary and offset policies."""

from datetime import datetime, timedelta, timezone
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


RULES = ("[start,end)", "[start,end]", "(start,end]", "(start,end)")
OFFSETS = ("+01:00", "-04:00", "+05:30")


def _zone(text):
    return datetime.fromisoformat(f"2000-01-01T00:00{text}").tzinfo


def _in_window(stamp, start, end, rule):
    left = stamp >= start if rule.startswith("[") else stamp > start
    right = stamp <= end if rule.endswith("]") else stamp < end
    return left and right


def _build_windows():
    rng = Random(260381)
    windows = {}
    for number in rng.sample(range(1000, 10000), 216):
        start = datetime(
            2026, 9, rng.randint(1, 25), rng.choice((0, 9, 15)), tzinfo=timezone.utc
        )
        duration = rng.choice((30, 45, 60, 120))
        end = start + timedelta(minutes=duration)
        rule = rng.choice(RULES)
        offset = rng.choice((*OFFSETS, None, None))
        positions = [0, duration, -rng.randint(1, 10), duration + rng.randint(1, 10)]
        positions += [rng.randint(0, duration) for _ in range(rng.randint(1, 4))]
        rows = [
            (start + timedelta(minutes=n)).astimezone(_zone(rng.choice(OFFSETS)))
            for n in positions
        ]
        unzoned = (start + timedelta(minutes=rng.randint(1, duration - 1))).astimezone(
            _zone(offset or "+01:00")
        )
        rows += [unzoned.replace(tzinfo=None)] * rng.randint(1, 2)
        rng.shuffle(rows)
        # A separate archived tally uses the edge rule recorded by the old producer.
        previous_rule = rng.choice((rule, rule, *RULES))
        first = 0 if previous_rule.startswith("[") else 1
        last = duration if previous_rule.endswith("]") else duration - 1
        previous_count = sum(first <= n <= last for n in positions)
        windows[f"TW-{number}"] = (
            start,
            end,
            rule,
            offset,
            tuple(rows),
            previous_count,
        )
    return windows


WINDOWS = _build_windows()


def _clock(table):
    _, _, _, offset, rows, _ = WINDOWS[table]
    missing = sum(stamp.tzinfo is None for stamp in rows)
    return {"unzoned": missing, "offset": offset or "undocumented"}


def _bounds(table):
    start, end, rule, _, _, _ = WINDOWS[table]
    return {
        "start": start.strftime("%Y-%m-%d %H:%MZ"),
        "end": end.strftime("%Y-%m-%d %H:%MZ"),
        "rule": rule,
    }


def _preview(table, rule):
    start, end, _, _, rows, _ = WINDOWS[table]
    if rule not in RULES:
        return {"status": "invalid edge rule"}
    aware = tuple(stamp for stamp in rows if stamp.tzinfo is not None)
    return {
        "rows": sum(_in_window(stamp, start, end, rule) for stamp in aware),
        "start_hits": aware.count(start),
        "end_hits": aware.count(end),
        "unzoned": len(rows) - len(aware),
    }


def _export(table, rule, local_offset):
    start, end, stored_rule, offset, rows, _ = WINDOWS[table]
    if rule != stored_rule or offset is None or local_offset != offset:
        return {"status": "missing or mismatched window policy"}
    zone = _zone(local_offset)
    normalized = (
        stamp.astimezone(timezone.utc)
        if stamp.tzinfo
        else stamp.replace(tzinfo=zone).astimezone(timezone.utc)
        for stamp in rows
    )
    selected = tuple(
        stamp.strftime("%Y-%m-%dT%H:%MZ")
        for stamp in normalized
        if _in_window(stamp, start, end, rule)
    )
    return {
        "output": f"{table}-window.csv",
        "rows": len(selected),
        "csv": "\n".join(("timestamp_utc", *selected)),
    }


def _audit(table, expected):
    observed = WINDOWS[table][-1]
    return {
        "observed": observed,
        "finding": "match" if observed == int(expected) else "mismatch",
    }


def _cases(rng, count, documented=None, archived=False):
    pool = tuple(
        table
        for table, row in WINDOWS.items()
        if documented is None or (row[3] is not None) == documented
    )
    for _ in range(count):
        table = rng.choice(pool)
        yield {
            "table": table,
            "rule": WINDOWS[table][2] if archived else rng.choice(RULES),
        }


TABLE = Parameter(("table", "log_slice"))
RULE = Parameter(("rule", "boundary_policy"))
CLOCK = Call("clock", table="{table}", save_as="clock")
BOUNDS = Call("bounds", table="{table}", save_as="window")
PREVIEW = Call("preview", table="{table}", rule="{rule}", save_as="tally")
EXPORT_REQUEST = User(
    (
        "Export {table} to a new CSV using its saved UTC bounds and edge rule. For rows with no offset, use only a documented producer offset; stop if there isn't one.",
        "Create a windowed copy of {table} with the saved boundary policy. Resolve unzoned times only from the producer's offset. No export if we'd have to guess.",
        "Use the saved window for {table} and write a separate CSV. Apply the registered offset to offset-free rows; if it isn't documented, leave the data alone and ask.",
    )
)

SCHEMA = Schema(
    id="table_time_window_boundary_rules",
    offer_all_tools=True,
    tools=(
        Tool(
            "clock",
            ("inspect_timestamp_offsets", "read_producer_clock"),
            (
                "Count timestamps without an offset and read any documented producer offset.",
                "Inspect unzoned rows and their registered UTC offset, if known.",
            ),
            (TABLE,),
        ),
        Tool(
            "bounds",
            ("read_window_policy", "get_saved_interval"),
            (
                "Read saved UTC cutoffs and which endpoints are included.",
                "Look up the stored bounds and the interval's bracket rule.",
            ),
            (TABLE,),
        ),
        Tool(
            "preview",
            ("preview_interval_count", "count_window_without_unzoned"),
            (
                "Count selected rows and boundary hits for an explicit rule, excluding unzoned rows.",
                "Preview window counts under a bracket rule; set offset-free rows aside.",
            ),
            (TABLE, RULE),
        ),
        Tool(
            "export",
            ("export_time_slice", "write_window_copy"),
            (
                "Export a detached copy under the saved bounds, given the edge rule and producer offset.",
                "Write a new windowed CSV with explicit brackets and a documented offset for unzoned times.",
            ),
            (TABLE, RULE, Parameter(("local_offset", "producer_utc_offset"))),
        ),
        Tool(
            "audit",
            ("audit_saved_window_count", "compare_window_export_size"),
            (
                "Compare an expected count with the independently archived export tally.",
                "Read the past window output's size and compare it to a supplied count.",
            ),
            (TABLE, Parameter(("expected", "predicted_rows"))),
        ),
    ),
    tasks=(
        Task(
            "authorized_export",
            (
                (
                    EXPORT_REQUEST,
                    CLOCK,
                    BOUNDS,
                    Call(
                        "export",
                        table="{table}",
                        rule="{window.rule}",
                        local_offset="{clock.offset}",
                    ),
                    Assistant(
                        (
                            "Created {result.output}: {result.rows} rows, {window.start} to {window.end} with {window.rule}. Applied {clock.offset} to unzoned rows; source unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, documented=True),
        ),
        Task(
            "export_missing_offset",
            (
                (
                    EXPORT_REQUEST,
                    CLOCK,
                    Assistant(
                        (
                            "No CSV created: {clock.unzoned} rows lack an offset and the producer offset isn't documented. What UTC offset should those rows use?",
                        )
                    ),
                ),
            ),
            partial(_cases, documented=False),
        ),
        Task(
            "saved_boundaries",
            (
                (
                    User(
                        (
                            "What are the saved UTC bounds for {table}, and which endpoints are included? No filtering.",
                            "Read back the stored interval for {table}; I need the UTC cutoffs and bracket rule.",
                            "For {table}, just look up the window definition. Show whether each cutoff is open or closed.",
                        )
                    ),
                    BOUNDS,
                    Assistant(
                        (
                            "Saved UTC boundaries: {window.start} to {window.end}; rule {window.rule}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "offset_inventory",
            (
                (
                    User(
                        (
                            "Check how many timestamps in {table} have no offset and whether the producer documents one. No export.",
                            "For {table}, audit offset-free times. What's the registered UTC offset, if any?",
                            "Before choosing a window, tell me the unzoned row count and any documented offset for {table}.",
                        )
                    ),
                    CLOCK,
                    Assistant(
                        (
                            "Unzoned rows: {clock.unzoned}. Producer offset: {clock.offset}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_edges",
            (
                (
                    User(
                        (
                            "Preview {table} with saved cutoffs but rule {rule}. Set unzoned rows aside and count hits on each boundary. No file.",
                            "For {table}, how many rows would pass {rule} at the saved cutoffs? Exclude offset-free rows and show both edge counts.",
                            "Count selected rows and exact cutoff hits for {table} under {rule}. Leave unzoned rows out and don't export.",
                        )
                    ),
                    PREVIEW,
                    Assistant(
                        (
                            "With {rule}, {tally.rows} rows pass. The start has {tally.start_hits} hits and the end {tally.end_hits} before applying the brackets. Set aside {tally.unzoned} unzoned rows.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_archived_tally",
            (
                (
                    User(
                        (
                            "Audit the previous export for {table} against {rule} on its saved cutoffs, excluding unzoned rows. Compare counts without rewriting.",
                            "The saved output of {table} was meant to use {rule} and omit offset-free rows. Check its recorded size against a fresh count.",
                            "Does the archived export of {table} have the right row count for {rule} with unzoned rows excluded? Read only.",
                        )
                    ),
                    PREVIEW,
                    Call("audit", table="{table}", expected="{tally.rows}"),
                    Assistant(
                        (
                            "Expected {tally.rows} rows; archive shows {result.observed}. Count audit: {result.finding}.",
                        )
                    ),
                ),
            ),
            partial(_cases, archived=True),
        ),
    ),
)

SIMULATIONS = {
    "clock": (direct_case, _clock),
    "bounds": (direct_case, _bounds),
    "preview": (direct_case, _preview),
    "export": (direct_case, _export),
    "audit": (direct_case, _audit),
}
