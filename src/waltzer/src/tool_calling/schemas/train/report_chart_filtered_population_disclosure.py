"""Audit chart population disclosures against source and companion table evidence."""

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
    rng = Random("population disclosure fixtures")
    records = {}
    # Reserve distinct fixtures for each caption outcome before selecting IDs.
    outcomes = ("draft", "keep", "conflict", "missing") * 250
    for key, outcome in zip(
        rng.sample(range(10000, 90000), len(outcomes)), outcomes, strict=True
    ):
        region = rng.choice(("East", "North", "Harbor", "Upland"))
        kept, pending, outside = (
            rng.randint(6, 40),
            rng.randint(2, 12),
            rng.randint(3, 20),
        )
        eligible = f"Approved responses from {region}"
        first = rng.randint(1, kept - 1)
        extra = (
            pending
            if outcome == "conflict"
            else rng.choice((0, pending))
            if outcome == "missing"
            else 0
        )
        render_labels = (first, kept - first + extra)
        records[f"C{key}"] = {
            "population": eligible,
            "included": kept,
            "pending": pending,
            "outside": outside,
            "complete": outcome != "missing",
            "caption_rev": f"r{rng.randint(2, 19)}",
            "caption": eligible
            if outcome == "keep"
            else "All responses"
            if outcome == "draft"
            else rng.choice(("All responses", eligible)),
            "render_labels": render_labels,
            "query": f"Q{rng.randrange(100, 900)}",
        }
    return records


CHARTS = _fixtures()


def _source(chart):
    row = CHARTS[chart]
    if not row["complete"]:
        return {
            "population": "unknown",
            "note": "Saved source filter missing; exclusions and totals unconfirmed.",
        }
    return {
        "population": row["population"],
        "note": (
            f"Saved filter {row['query']} selects {row['population']} ({row['included']} rows); "
            f"excludes {row['pending']} pending in region and {row['outside']} outside region."
        ),
        "count": str(row["included"]),
    }


def _table(chart):
    row = CHARTS[chart]
    return {
        "population": "All responses, including pending and outside the chart region",
        "count": str(row["included"] + row["pending"] + row["outside"]),
    }


def _caption(chart):
    row = CHARTS[chart]
    return {"revision": row["caption_rev"], "text": row["caption"]}


def _render(chart):
    return {"count": str(sum(CHARTS[chart]["render_labels"]))}


def _draft(chart, revision, population):
    source, caption = _source(chart), _caption(chart)
    if (
        source["population"] == "unknown"
        or population != source["population"]
        or revision != caption["revision"]
        or caption["text"] == population
        or source["count"] != _render(chart)["count"]
    ):
        return {"text": "No supported change."}
    return {"text": f"Saved source filter: {population} only."}


def _cases(rng, count, select=lambda row: True):
    charts = tuple(chart for chart, row in CHARTS.items() if select(row))
    for chart in rng.sample(charts, count):
        row = CHARTS[chart]
        agreement = "agree" if _counts_match(row) else "differ"
        yield {"chart": chart, "agreement": agreement}


def _counts_match(row):
    return sum(row["render_labels"]) == row["included"]


def _needs_draft(row):
    return (
        row["complete"] and _counts_match(row) and row["caption"] != row["population"]
    )


CHART = Parameter(("chart", "figure_ref"))
SOURCE = Call("source", save_as="src", chart="{chart}")
TABLE = Call("table", save_as="tab", chart="{chart}")
CAPTION = Call("caption", save_as="cap", chart="{chart}")
RENDER = Call("render", save_as="plot", chart="{chart}")
VERIFY = User(
    (
        "Do {chart}'s plotted count labels sum to the source eligible count?",
        "Verify {chart}'s label total versus the saved filter count independently.",
        "Compare the rendered counts and source count for {chart}; leave the report alone.",
    )
)
CORRECT = User(
    (
        "Check {chart}'s caption against the saved filter and rendered count. Draft a local fix only if supported.",
        "For {chart}, draft revised caption scope locally only if the filter and plot support the change.",
        "Does {chart}'s caption misstate its population? If source and render evidence support it, draft a fix; don't publish.",
    )
)

SCHEMA = Schema(
    id="report_chart_filtered_population_disclosure",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_chart_filter_log", "inspect_figure_population"),
            (
                "Read saved chart predicates, exclusions and eligible count.",
                "Trace chart eligibility from its source log.",
            ),
            (CHART,),
        ),
        Tool(
            "table",
            ("read_companion_table_scope", "inspect_table_population"),
            (
                "Read companion table population and count.",
                "Read table eligibility separately from chart filters.",
            ),
            (CHART,),
        ),
        Tool(
            "caption",
            ("read_chart_caption", "inspect_caption_claim"),
            (
                "Read current caption wording and revision.",
                "Get the chart's caption claim, not its actual filter.",
            ),
            (CHART,),
        ),
        Tool(
            "render",
            ("read_plot_label_total", "sum_rendered_counts"),
            (
                "Read total from rendered count labels.",
                "Observe plotted count separately from source.",
            ),
            (CHART,),
        ),
        Tool(
            "draft",
            ("draft_caption_scope", "stage_population_wording"),
            (
                "Draft locally only if source and rendered counts agree; never publish.",
                "Stage supported scope for a caption revision.",
            ),
            (
                CHART,
                Parameter(("revision", "caption_rev")),
                Parameter(("population", "confirmed_scope")),
            ),
        ),
    ),
    tasks=(
        Task(
            "source_exclusions",
            (
                (
                    User(
                        (
                            "What does {chart}'s actual source filter exclude?",
                            "Trace {chart}'s inclusion rule and rejected rows from its source, not the caption.",
                            "Which responses feed {chart}? Use the saved query and note any missing evidence.",
                        )
                    ),
                    SOURCE,
                    Assistant(("{src.note}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "table_population",
            (
                (
                    User(
                        (
                            "For {chart}, give me the companion table's population, not the chart's.",
                            "Does the table beside {chart} include pending responses? Read its scope and count.",
                            "Look at the companion table for {chart}. Who is eligible there, and how many?",
                        )
                    ),
                    TABLE,
                    Assistant(("{tab.population}: {tab.count} rows.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_caption",
            (
                (
                    User(
                        (
                            "Read the eligibility claim printed under {chart}; don't audit it.",
                            "What wording does the current {chart} caption use for scope?",
                            "Quote {chart}'s caption claim about which responses it shows.",
                        )
                    ),
                    CAPTION,
                    Assistant(
                        (
                            "Caption {cap.revision} says: ‘{cap.text}’. That is the claim, not the filter.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_populations",
            (
                (
                    User(
                        (
                            "Why can't I assume {chart} and its companion table count the same population?",
                            "Compare the chart and companion-table eligibility for {chart}, including exclusions.",
                            "Contrast {chart}'s saved filter with the broader companion table scope.",
                        )
                    ),
                    SOURCE,
                    TABLE,
                    Assistant(
                        (
                            "{src.note} Companion table: {tab.population} ({tab.count} rows).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_render",
            (
                (
                    VERIFY,
                    RENDER,
                    SOURCE,
                    Assistant(
                        (
                            "Rendered labels total {plot.count}; the saved filter selects {src.count}. Those counts {agreement}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, lambda row: row["complete"]),
        ),
        Task(
            "unverified_render",
            (
                (
                    VERIFY,
                    RENDER,
                    SOURCE,
                    Assistant(
                        (
                            "Rendered labels total {plot.count}. {src.note} The rendered total is unverified.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, lambda row: not row["complete"]),
        ),
        Task(
            "correct_caption",
            (
                (
                    CORRECT,
                    CAPTION,
                    SOURCE,
                    RENDER,
                    Call(
                        "draft",
                        chart="{chart}",
                        revision="{cap.revision}",
                        population="{src.population}",
                    ),
                    Assistant(
                        (
                            "The caption says ‘{cap.text}’. {src.note} Rendered count: {plot.count}. Local draft: ‘{result.text}’ Nothing published.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, _needs_draft),
        ),
        Task(
            "retain_caption",
            (
                (
                    CORRECT,
                    CAPTION,
                    SOURCE,
                    RENDER,
                    Assistant(
                        (
                            "‘{cap.text}’ matches the saved filter, and its {src.count} eligible rows agree with the rendered count. No draft.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(
                rng,
                count,
                lambda row: (
                    row["complete"]
                    and _counts_match(row)
                    and row["caption"] == row["population"]
                ),
            ),
        ),
        Task(
            "defer_conflicting_render",
            (
                (
                    CORRECT,
                    CAPTION,
                    SOURCE,
                    RENDER,
                    Assistant(
                        (
                            "The caption says ‘{cap.text}’. {src.note} The rendered total of {plot.count} disagrees, so the plotted population is unverified. No draft.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(
                rng, count, lambda row: row["complete"] and not _counts_match(row)
            ),
        ),
        Task(
            "defer_caption",
            (
                (
                    CORRECT,
                    CAPTION,
                    SOURCE,
                    RENDER,
                    Assistant(
                        (
                            "The caption says ‘{cap.text}’. Rendered labels total {plot.count}. {src.note} A count alone can't identify the population; no draft.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, lambda row: not row["complete"]),
        ),
    ),
)

SIMULATIONS = {
    "source": (direct_case, _source),
    "table": (direct_case, _table),
    "caption": (direct_case, _caption),
    "render": (direct_case, _render),
    "draft": (direct_case, _draft),
}
