"""Recover a plotted total without silently inventing an allocation basis."""

from datetime import date, timedelta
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


def _allocate(rows, start, stop, method):
    if method == "proportional (basis unrecorded)":
        return None
    contributions = []
    for ref, lo, hi, total in rows:
        if method == "observation start":
            amount = total if start <= lo < stop else 0
        elif method == "calendar-day overlap":
            days = max(0, (min(stop, hi) - max(start, lo)).days)
            amount = total * days // (hi - lo).days
        else:
            raise ValueError(f"Unknown allocation method: {method}")
        contributions.append((ref, amount))
    return contributions


def _fixtures():
    rng = Random("aggregation lineage fixtures")
    marks, runs = {}, {}
    methods = (
        "observation start",
        "calendar-day overlap",
        "proportional (basis unrecorded)",
    ) * 250
    mark_keys = rng.sample(range(1000, 9000), len(methods))
    run_keys = rng.sample(range(1000, 9000), len(methods))
    for mark_key, run_key, method in zip(mark_keys, run_keys, methods, strict=True):
        start = date(2025, 1, 1) + timedelta(days=rng.randrange(400))
        stop = start + timedelta(days=rng.randint(5, 14))
        rows = []
        for ref, edge in zip(
            rng.sample(range(100, 999), 2), (start, stop), strict=True
        ):
            left, right = rng.randint(1, 3), rng.randint(1, 3)
            rows.append(
                (
                    f"S{ref}",
                    edge - timedelta(days=left),
                    edge + timedelta(days=right),
                    (left + right) * rng.randint(2, 12),
                )
            )
        # The render can have a cached copy of the input amounts. Rebuilds use
        # the retained source, not the cached inputs behind the observed label.
        cached_rows = [
            (ref, lo, hi, total + (hi - lo).days * rng.choice((0, 0, 0, 2)))
            for ref, lo, hi, total in rows
        ]
        plotted_parts = _allocate(cached_rows, start, stop, method)
        rendered = (
            rng.randint(8, 45)
            if plotted_parts is None
            else sum(amount for _, amount in plotted_parts)
        )
        run = f"J{run_key}"
        runs[run] = (rows, method)
        marks[f"M{mark_key}"] = {
            "run": run,
            "start": str(start),
            "stop": str(stop),
            "shown": str(rendered),
        }
    return marks, runs


MARKS, RUNS = _fixtures()


def _mark(mark):
    return MARKS[mark]


def _source(run):
    rows, _ = RUNS[run]
    return {
        "rows": "; ".join(
            f"{ref}: [{lo}, {hi}) = {total}" for ref, lo, hi, total in rows
        )
    }


def _policy(run):
    return {"method": RUNS[run][1]}


def _calculate(run, start, stop, method):
    rows, configured = RUNS[run]
    if method != configured:
        raise ValueError("Requested method is not the recorded policy")
    parts = _allocate(rows, date.fromisoformat(start), date.fromisoformat(stop), method)
    if parts is None:
        return {
            "detail": "Cannot apportion the spanning rows; no proportional basis was recorded."
        }
    total = str(sum(amount for _, amount in parts))
    return {
        "total": total,
        "detail": f"{total} from "
        + ", ".join(f"{ref}={amount}" for ref, amount in parts)
        + ".",
    }


def _compare(expected, observed):
    return (
        "matches the independent mark"
        if expected == observed
        else "disagrees with the independent mark"
    )


def _cases(rng, count, basis_known=None):
    choices = tuple(
        mark
        for mark, observed in MARKS.items()
        if basis_known is None
        or (_policy(observed["run"])["method"] != "proportional (basis unrecorded)")
        == basis_known
    )
    for mark in rng.sample(choices, count):
        yield {"mark": mark, "run": MARKS[mark]["run"]}


MARK = Parameter(("mark", "bar_ref"))
RUN = Parameter(("run", "aggregation_job"))
READ_MARK = Call("mark", save_as="plot", mark="{mark}")
FOLLOW = Call("policy", save_as="rule", run="{plot.run}")
COMPUTE = Call(
    "calculate",
    save_as="calc",
    run="{plot.run}",
    start="{plot.start}",
    stop="{plot.stop}",
    method="{rule.method}",
)
VERIFY = User(
    (
        "Check if the reconstructed total for {mark} agrees with the rendered value. Flag anything blocking verification.",
        "Does {mark}'s actual label match the total under its recorded allocation policy? Never guess a missing basis.",
        "Verify {mark} against an independent recomputation, using its exact window and documented method.",
    )
)
WINDOW = "[{plot.start}, {plot.stop})"

SCHEMA = Schema(
    id="report_chart_aggregation_lineage_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "mark",
            ("read_rendered_mark", "observe_plot_total"),
            (
                "Read plotted total, job and exact [start, stop) dates.",
                "Read a mark's label, period and job pointer.",
            ),
            (MARK,),
        ),
        Tool(
            "source",
            ("list_spanning_observations", "read_aggregation_inputs"),
            (
                "Read source IDs, [start, stop) spans and totals.",
                "List original observations for the job.",
            ),
            (RUN,),
        ),
        Tool(
            "policy",
            ("read_allocation_policy", "inspect_period_assignment"),
            (
                "Read the job's allocation method and basis.",
                "Get the recorded observation-to-period rule.",
            ),
            (RUN,),
        ),
        Tool(
            "calculate",
            ("recompute_period_total", "allocate_observations"),
            (
                "Allocate job inputs to [start, stop) under its recorded method.",
                "Recompute contributions; never assume a proportional basis.",
            ),
            (
                RUN,
                Parameter(("start", "inclusive_date")),
                Parameter(("stop", "exclusive_date")),
                Parameter(("method", "allocation_rule")),
            ),
        ),
        Tool(
            "compare",
            ("compare_mark_totals", "check_label_against_rebuild"),
            (
                "Compare a computed total and an independently observed label.",
                "Check mark agreement from two totals.",
            ),
            (
                Parameter(("expected", "computed")),
                Parameter(("observed", "label_total")),
            ),
        ),
    ),
    tasks=(
        Task(
            "read_mark",
            (
                (
                    User(
                        (
                            "Read the plotted total and exact dates for {mark}; no recomputation.",
                            "What does the chart actually show for {mark}, and for what boundaries?",
                            "Record the observed label and exact period for {mark}.",
                        )
                    ),
                    READ_MARK,
                    Assistant(
                        (
                            "{mark} shows {plot.shown} for "
                            + WINDOW
                            + " from job {plot.run}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_sources",
            (
                (
                    User(
                        (
                            "List raw contributing observation records for job {run}, with spans and totals.",
                            "Give me the source IDs and original dated amounts for {run}, not the bar label.",
                            "Which raw observations and exact source boundaries are in aggregation job {run}?",
                        )
                    ),
                    Call("source", run="{run}"),
                    Assistant(("Source spans are half-open: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_policy",
            (
                (
                    User(
                        (
                            "How did job {run} assign spanning observations to periods?",
                            "Read the allocation method for {run}; do not infer a weighting basis.",
                            "Which period allocation rule is recorded for {run}? No calculation.",
                        )
                    ),
                    Call("policy", run="{run}"),
                    Assistant(("Recorded allocation: {result.method}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lineage_handoff",
            (
                (
                    User(
                        (
                            "Write a lineage handoff for {mark} with period, input spans and allocation. Preserve source IDs.",
                            "Trace {mark}'s total from the originals. Keep exact boundaries, source references and any missing basis.",
                            "Give the reproducible path for {mark}: its period, spanning rows and documented contributions.",
                        )
                    ),
                    READ_MARK,
                    Call("source", save_as="src", run="{plot.run}"),
                    FOLLOW,
                    COMPUTE,
                    Assistant(
                        (
                            WINDOW
                            + " shows {plot.shown}. Input spans: {src.rows}. Method: {rule.method}. {calc.detail}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_mark",
            (
                (
                    VERIFY,
                    READ_MARK,
                    FOLLOW,
                    COMPUTE,
                    Call("compare", expected="{calc.total}", observed="{plot.shown}"),
                    Assistant(
                        (
                            "For "
                            + WINDOW
                            + ", {calc.detail} This {result} ({plot.shown}); method: {rule.method}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, True),
        ),
        Task(
            "verification_blocked",
            (
                (
                    VERIFY,
                    READ_MARK,
                    FOLLOW,
                    Assistant(
                        (
                            "The label is {plot.shown} for "
                            + WINDOW
                            + ". The job says {rule.method}; I can't verify a total without that basis.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, False),
        ),
    ),
)

SIMULATIONS = {
    "mark": (direct_case, _mark),
    "source": (direct_case, _source),
    "policy": (direct_case, _policy),
    "calculate": (direct_case, _calculate),
    "compare": (direct_case, _compare),
}
