"""Distinguish pooled exposure from an equal-group mean in local ticket reports."""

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


def _percent(hits, base):
    return Decimal(100) * hits / base


def _format_rate(rate):
    return f"{rate:.2f}%"


def _build_reports():
    rng = Random(72711)
    reports = {}
    for number in rng.sample(range(1000, 10000), 240):
        small, large = rng.randint(8, 24), rng.randint(95, 190)
        hits = rng.randint(1, small - 1), rng.randint(2, large - 2)
        metric = rng.choice(
            ("first-day closure", "same-shift closure", "first-contact resolution")
        )
        basis = rng.choice(("opened tickets", "assigned tickets"))
        period = rng.choice(("June", "July", "August"))
        difference = rng.choice(
            (None, None, None, "metric", "basis", "period", "overlap")
        )
        other_metric = "seven-day closure" if difference == "metric" else metric
        other_basis = "answered tickets" if difference == "basis" else basis
        other_period = "May" if difference == "period" else period
        published_hits = sum(hits) + rng.choice((0, 0, -1, 1))
        reports[f"TR-{number}"] = (
            (hits[0], small),
            (hits[1], large),
            (metric, basis, period),
            (other_metric, other_basis, other_period),
            difference == "overlap",
            _format_rate(_percent(published_hits, small + large)),
        )
    return reports


REPORTS = _build_reports()


def _definitions(report):
    _, _, a, b, overlap, _ = REPORTS[report]
    issue = next(
        (
            name
            for name, left, right in zip(("metric", "denominator", "period"), a, b)
            if left != right
        ),
        None,
    )
    issue = (
        "groups overlap"
        if overlap
        else f"different {issue}"
        if issue
        else "comparable and disjoint"
    )
    return {"A": "; ".join(a), "B": "; ".join(b), "finding": issue}


def _counts(report):
    a, b, *_ = REPORTS[report]
    return {"A": f"{a[0]}/{a[1]}", "B": f"{b[0]}/{b[1]}"}


def _pooled(report):
    if _definitions(report)["finding"] != "comparable and disjoint":
        return {"finding": "pooling refused"}
    a, b, *_ = REPORTS[report]
    hits, base = a[0] + b[0], a[1] + b[1]
    return {"fraction": f"{hits}/{base}", "rate": _format_rate(_percent(hits, base))}


def _equal(report):
    definitions = _definitions(report)
    if definitions["finding"].startswith("different "):
        return {"summary": f"No equal-group mean: {definitions['finding']}."}
    a, b, *_ = REPORTS[report]
    rate = _format_rate((_percent(*a) + _percent(*b)) / 2)
    note = (
        " The groups overlap, so this is not a distinct-ticket rate."
        if definitions["finding"] == "groups overlap"
        else ""
    )
    return {"summary": f"The equal-group mean is {rate}.{note}"}


def _audit(report, recomputed):
    published = REPORTS[report][-1]
    status = "match" if recomputed == published else "mismatch"
    return {"published": published, "status": status}


def _cases(rng, count, comparable=None):
    pool = tuple(
        report
        for report in REPORTS
        if comparable is None
        or (_definitions(report)["finding"] == "comparable and disjoint") == comparable
    )
    for _ in range(count):
        yield {"report": rng.choice(pool)}


REPORT = Parameter(("report", "ticket_snapshot"))
DEFINITIONS = Call("definitions", report="{report}", save_as="scope")
POOLED = Call("pooled", report="{report}", save_as="pooled")
POOL_REQUEST = User(
    (
        "Give me the overall ticket rate in {report}, weighted by denominator. Check that the groups can be combined first; don't pool them if they can't.",
        "For {report}, sum the numerators and denominators only if the two groups are comparable and disjoint. What's the pooled rate?",
        "Can we report one rate across both groups in {report}? Check the definitions and overlap before giving a denominator-weighted figure.",
    )
)
AUDIT_REQUEST = User(
    (
        "Audit the published pooled rate for {report} against the live counts, to two decimals. Only do the comparison if pooling is valid.",
        "Does the posted overall rate for {report} match a fresh two-decimal calculation? Check whether combining the groups is valid first.",
        "Review {report}: check whether we can pool the groups, then compare the recomputed rate to the published one. Stop if pooling isn't justified.",
    )
)
REFUSE = Assistant(
    ("I didn't pool the groups: {scope.finding} (A: {scope.A}; B: {scope.B}).",)
)

SCHEMA = Schema(
    id="table_weighted_rate_aggregation",
    offer_all_tools=True,
    tools=(
        Tool(
            "definitions",
            ("read_rate_definitions", "inspect_rate_scope"),
            (
                "Read group metric, denominator basis, period and overlap.",
                "Check whether two groups report the same measure without double counting.",
            ),
            (REPORT,),
        ),
        Tool(
            "counts",
            ("read_group_counts", "get_rate_inputs"),
            (
                "Read each group's numerator and denominator without aggregating.",
                "Show the raw count fractions for groups A and B.",
            ),
            (REPORT,),
        ),
        Tool(
            "pooled",
            ("pool_rate_counts", "calculate_weighted_rate"),
            (
                "Sum compatible group counts and divide by their combined denominator.",
                "Compute a denominator-weighted rate for comparable, disjoint groups.",
            ),
            (REPORT,),
        ),
        Tool(
            "equal",
            ("mean_group_rates", "calculate_equal_group_mean"),
            (
                "Average compatible group rates, giving each group one vote.",
                "Compute an unweighted mean of compatible rates, not a pooled fraction.",
            ),
            (REPORT,),
        ),
        Tool(
            "audit",
            ("compare_published_rate", "audit_posted_percentage"),
            (
                "Compare a fresh two-decimal percent with the separately posted figure.",
                "Read the published pooled rate and check it against the supplied percentage.",
            ),
            (REPORT, Parameter(("recomputed", "fresh_percentage"))),
        ),
    ),
    tasks=(
        Task(
            "pool",
            (
                (
                    POOL_REQUEST,
                    DEFINITIONS,
                    POOLED,
                    Assistant(
                        (
                            "The groups are comparable and disjoint. The pooled rate is {pooled.fraction} = {pooled.rate}.",
                        )
                    ),
                ),
            ),
            partial(_cases, comparable=True),
        ),
        Task(
            "pool_blocked",
            ((POOL_REQUEST, DEFINITIONS, REFUSE),),
            partial(_cases, comparable=False),
        ),
        Task(
            "equal_weight",
            (
                (
                    User(
                        (
                            "Give A and B equal weight in {report}, regardless of their ticket volumes. What is the mean of their rates?",
                            "For {report}, average the two group percentages, not the underlying tickets.",
                            "I need the typical group's rate for {report}: use an arithmetic mean, not a pooled denominator.",
                        )
                    ),
                    Call("equal", report="{report}"),
                    Assistant(
                        ("{result.summary} This does not weight by ticket volume.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_counts",
            (
                (
                    User(
                        (
                            "List the numerator and denominator for each group in {report}. No overall rate yet.",
                            "I need the two source fractions from {report}, not a mean or pooled result.",
                            "Before we choose a rollup, pull the counts behind A and B in {report} without combining them.",
                        )
                    ),
                    Call("counts", report="{report}"),
                    Assistant(
                        ("A: {result.A}. B: {result.B}. No aggregation performed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_scope",
            (
                (
                    User(
                        (
                            "Check how A and B in {report} define their rates. Don't pick a summary method.",
                            "Before we decide how to summarize {report}, compare its periods, denominators, metrics and overlap.",
                            "Are the two groups in {report} comparable without double counting? Just inspect the definitions for now.",
                        )
                    ),
                    DEFINITIONS,
                    Assistant(
                        (
                            "A: {scope.A}. B: {scope.B}. Scope check: {scope.finding}. I haven't aggregated either rate.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    AUDIT_REQUEST,
                    DEFINITIONS,
                    POOLED,
                    Call("audit", report="{report}", recomputed="{pooled.rate}"),
                    Assistant(
                        (
                            "Fresh pooled rate: {pooled.rate}; published: {result.published}. Audit: {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, comparable=True),
        ),
        Task(
            "audit_blocked",
            ((AUDIT_REQUEST, DEFINITIONS, REFUSE),),
            partial(_cases, comparable=False),
        ),
    ),
)

SIMULATIONS = {
    "definitions": (direct_case, _definitions),
    "counts": (direct_case, _counts),
    "pooled": (direct_case, _pooled),
    "equal": (direct_case, _equal),
    "audit": (direct_case, _audit),
}
