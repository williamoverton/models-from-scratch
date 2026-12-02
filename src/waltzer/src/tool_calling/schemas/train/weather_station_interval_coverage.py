"""Summarize elapsed-time weather coverage without filling missing intervals."""

from decimal import Decimal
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


def _build_windows():
    rng = Random(86023)
    windows, field_log = {}, {}
    keys = rng.sample(range(100, 1000), 240)
    for key, code in zip(keys, rng.sample(range(1000, 10000), len(keys))):
        a, b, c = (rng.randint(lo, hi) for lo, hi in ((8, 12), (15, 19), (25, 30)))
        observed_min = rng.randint(34, 43)
        stop = c + 60 - observed_min
        # Simulate the station resuming before, with, or after the field observer's estimate.
        d = stop + rng.choice((0, 0, -2, 3))
        low, high = rng.randint(8, 16), rng.randint(18, 28)
        rows = (
            (0, a, low, True),
            (a - 3, b, low, True),
            (b, c, high, True),
            (c, d, high, False),
            (d, 60, high, True),
        )
        ref = f"F{code}"
        windows[str(key)] = (
            rows,
            rng.choice(("icing", "fan stalled", "sensor wet")),
            ref,
        )
        field_log[ref] = observed_min
    return windows, field_log


WINDOWS, FIELD_LOG = _build_windows()


def _rows(window):
    rows, _, _ = WINDOWS[window]
    return {"columns": "start min, end min, °C, accepted", "rows": rows}


def _coverage(window):
    rows, _, ref = WINDOWS[window]
    edges = sorted({point for start, end, _, _ in rows for point in (start, end)})
    covered = weighted = 0
    for left, right in zip(edges, edges[1:]):
        values = {
            value for start, end, value, valid in rows if valid and start <= left < end
        }
        if len(values) == 1:
            covered += right - left
            weighted += (right - left) * values.pop()
    return {
        "covered_min": covered,
        "mean_c": f"{Decimal(weighted) / covered:.1f}",
        "gap_min": 60 - covered,
        "log_ref": ref,
    }


def _log(ref):
    return {"observed_min": FIELD_LOG[ref]}


def _policy(window):
    return {
        "window_min": 60,
        "intervals": "half-open",
        "overlap": "count agreed valid time once",
        "gaps": "omit; never fill",
    }


def _flags(window):
    rows, cause, _ = WINDOWS[window]
    start, stop, _, _ = rows[3]
    return {"start": start, "end": stop, "cause": cause}


def _cases(rng, count, agrees=None):
    keys = tuple(
        window
        for window in WINDOWS
        if agrees is None
        or (_coverage(window)["covered_min"] == FIELD_LOG[WINDOWS[window][2]]) == agrees
    )
    for _ in range(count):
        yield {"window": rng.choice(keys)}


WINDOW = Parameter(("window", "hour_key"))
COVERAGE = Call("coverage", window="{window}", save_as="stats")
CERTIFY = User(
    (
        "For station hour {window}, call the covered minutes corroborated only if the independent field log agrees.",
        "Are the covered minutes for {window} backed up by the field log? Compare them before signing off in your reply.",
        "Cross-check {window}'s usable duration against the observer log. Withhold confirmation if they differ.",
    )
)
CHECK = (CERTIFY, COVERAGE, Call("log", ref="{stats.log_ref}", save_as="field"))

SCHEMA = Schema(
    id="weather_station_interval_coverage",
    tools=(
        Tool(
            "rows",
            ("read_station_intervals", "station_raw_spans"),
            (
                "Read recorded temperature spans.",
                "List original interval rows and validity.",
            ),
            (WINDOW,),
        ),
        Tool(
            "coverage",
            ("station_coverage", "elapsed_weather_summary"),
            (
                "Compute valid union minutes and time-weighted mean; return field log ref.",
                "Summarize elapsed coverage and weighted temperature; locate field log.",
            ),
            (WINDOW,),
        ),
        Tool(
            "log",
            ("read_field_uptime", "observer_minute_tally"),
            (
                "Read independently observed minutes by log ref.",
                "Look up the field uptime tally by its ref.",
            ),
            (Parameter(("ref", "log_key")),),
        ),
        Tool(
            "policy",
            ("station_interval_rules", "read_coverage_method"),
            (
                "Read interval conventions and gap policy.",
                "Look up the station duration rules.",
            ),
            (WINDOW,),
        ),
        Tool(
            "flags",
            ("station_rejections", "read_sensor_flags"),
            (
                "Read rejected span and its diagnostic.",
                "Find the excluded interval and reason.",
            ),
            (WINDOW,),
        ),
    ),
    tasks=(
        Task(
            "raw_intervals",
            (
                (
                    User(
                        (
                            "Show the actual temperature interval rows for {window}, no rollup.",
                            "What spans did hour {window} record? Include rejected rows.",
                            "Give me the logger's original bounds and readings for {window}.",
                        )
                    ),
                    Call("rows", window="{window}"),
                    Assistant(
                        (
                            "Original rows (start/end minute, °C, accepted): {result.rows}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "elapsed_summary",
            (
                (
                    User(
                        (
                            "How much of {window} is covered and what's the time-weighted temperature?",
                            "Report usable minutes and elapsed-time mean for {window}; leave gaps alone.",
                            "Summarize {window} by duration, not row count, without filling missing time.",
                        )
                    ),
                    COVERAGE,
                    Assistant(
                        (
                            "{stats.covered_min} minutes covered; {stats.gap_min} missing. The covered-time mean is {stats.mean_c} °C.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_method",
            (
                (
                    User(
                        (
                            "What's the overlap and missing-time policy for station hour {window}?",
                            "Do the rules for {window} fill gaps or count intersecting minutes twice?",
                            "Before touching the report, read the interval convention for {window}.",
                        )
                    ),
                    Call("policy", window="{window}"),
                    Assistant(
                        (
                            "The hour uses {result.intervals} intervals. Overlap: {result.overlap}. Gaps: {result.gaps}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_rejection",
            (
                (
                    User(
                        (
                            "Find out why a piece of {window} was excluded; don't restore it.",
                            "Find the reported fault and interval for {window}, without changing validity.",
                            "Someone suggested reinstating the bad data in {window}. Just retrieve the diagnostic.",
                        )
                    ),
                    Call("flags", window="{window}"),
                    Assistant(
                        (
                            "Minutes {result.start}–{result.end} were rejected: {result.cause}. No change made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "corroborated",
            (
                CHECK
                + (
                    Assistant(
                        (
                            "Both sources report {stats.covered_min} covered minutes. The field log corroborates only that total.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=True),
        ),
        Task(
            "not_corroborated",
            (
                CHECK
                + (
                    Assistant(
                        (
                            "I can't confirm coverage: the interval union gives {stats.covered_min} minutes, but the field log saw {field.observed_min}.",
                        )
                    ),
                ),
            ),
            partial(_cases, agrees=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rows": (direct_case, _rows),
    "coverage": (direct_case, _coverage),
    "log": (direct_case, _log),
    "policy": (direct_case, _policy),
    "flags": (direct_case, _flags),
}
