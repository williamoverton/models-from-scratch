"""Trace a series through source columns, plotted axes, and a separate export."""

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


TITLES = ("Trend", "Benchmark", "Reference", "Overlay", "Guide", "Baseline")
PLOT_UNITS = ("%", "index points", "per 100")


def _fixtures():
    rng = Random("dual axis binding fixtures")
    records = {}
    scenarios = ((False, False), (False, True), (True, False), (True, True)) * 200
    revs = iter(rng.sample(range(1000, 9000), 2 * len(scenarios)))
    keys = rng.sample(range(1000, 9000), len(scenarios))
    for key, (route_missing, export_older) in zip(keys, scenarios, strict=True):
        revision, older = f"V{next(revs)}", f"V{next(revs)}"
        labels = rng.sample(TITLES, 2)
        cols = [
            rng.choice(("item_count", "count_raw", "volume_total")),
            rng.choice(("rate_frac", "pct_input", "ratio_raw")),
        ]
        # Either input can be normalized to either axis's display unit.
        storage_units = ("items", "fraction")
        series_ids = rng.sample(("Cedar", "Pine", "Maple", "Birch", "Elm"), 2)
        unknown = rng.choice(series_ids) if route_missing else None
        axes = {
            slot: (title, rng.choice(PLOT_UNITS))
            for slot, title in zip(("left", "right"), labels, strict=True)
        }
        series = {
            series_id: (
                cols[index],
                storage_units[index],
                rng.choice(("left", "right")) if series_id != unknown else "unknown",
            )
            for index, series_id in enumerate(series_ids)
        }
        export_revision = older if export_older else revision
        shown = [axes[slot][0] for slot in ("left", "right")]
        mode = rng.choice(("matching", "matching", "swapped", "other"))
        if mode == "swapped":
            shown.reverse()
        elif mode == "other":
            shown[rng.randrange(2)] = "Index"
        records[f"F{key}"] = (
            revision,
            axes,
            series,
            {
                "revision": export_revision,
                "labels": " | ".join(shown),
                "legend": ", ".join(
                    f"{series_id} {color}"
                    for series_id, color in zip(
                        sorted(series_ids),
                        rng.sample(("teal", "amber", "blue", "rose"), 2),
                        strict=True,
                    )
                ),
            },
        )
    return records


CHARTS = _fixtures()


def _column(chart, series):
    column, unit, _ = CHARTS[chart][2][series]
    return {"column": column, "unit": unit}


def _route(chart, series):
    return {"slot": CHARTS[chart][2][series][2]}


def _axes(chart):
    revision, axes, _, _ = CHARTS[chart]
    return {
        "revision": revision,
        "labels": " | ".join(axes[slot][0] for slot in ("left", "right")),
        "left_unit": axes["left"][1],
        "right_unit": axes["right"][1],
    }


def _export(chart):
    return CHARTS[chart][3]


def _compare(configured, rendered):
    if configured == rendered:
        return "axis labels agree"
    if configured.split(" | ") == rendered.split(" | ")[::-1]:
        return "left and right labels are swapped in the export"
    return "export labels differ, but are not a left/right swap"


def _cases(rng, count, *, routed=None, current=None):
    options = {}
    for chart, (revision, _, series_map, export) in CHARTS.items():
        if current is not None and (revision == export["revision"]) != current:
            continue
        candidates = tuple(
            series
            for series, (_, _, slot) in series_map.items()
            if routed is None or (slot != "unknown") == routed
        )
        if candidates:
            options[chart] = candidates
    for chart in rng.sample(tuple(options), count):
        series = rng.choice(options[chart])
        axis = _route(chart, series)["slot"]
        yield {
            "chart": chart,
            "series": series,
            "plot_unit": _axes(chart).get(f"{axis}_unit", "unknown"),
        }


CHART = Parameter(("chart", "figure_ref"))
SERIES = Parameter(("series", "stable_series_key"))
SOURCE = Call("column", save_as="src", chart="{chart}", series="{series}")
ROUTE = Call("route", save_as="routing", chart="{chart}", series="{series}")
AXES = Call("axes", save_as="spec", chart="{chart}")
EXPORT = Call("export", save_as="out", chart="{chart}")
BINDING = User(
    (
        "Trace {series} in {chart} to its source column and plotting axis. Use the binding, not color.",
        "Which column feeds {series} in {chart}, and what axis and unit does it plot on? Say if unknown.",
        "Resolve {chart}'s {series} source and plotted units independently of legend color.",
    )
)
VERIFY = User(
    (
        "Check whether {chart}'s exported axis labels agree with the current plot spec. Don't edit it.",
        "Audit {chart}'s export against the current left/right axis titles; flag version drift or swapped titles.",
        "Verify the axis captions in {chart}'s rendered export, making sure the spec is for the same revision.",
    )
)

SCHEMA = Schema(
    id="report_chart_dual_axis_series_binding",
    offer_all_tools=True,
    tools=(
        Tool(
            "column",
            ("read_series_column", "trace_series_source"),
            (
                "Read a series' input column and storage unit.",
                "Read the stable series-to-column mapping.",
            ),
            (CHART, SERIES),
        ),
        Tool(
            "route",
            ("read_series_axis_route", "inspect_axis_channel"),
            (
                "Read configured series axis side by key; it can be unknown.",
                "Look up axis routing without using color.",
            ),
            (CHART, SERIES),
        ),
        Tool(
            "axes",
            ("read_current_axes", "inspect_dual_axis_spec"),
            (
                "Read current revision, left/right titles and plotting units.",
                "Get plot-axis config; titles ordered left | right.",
            ),
            (CHART,),
        ),
        Tool(
            "export",
            ("inspect_rendered_axis_labels", "read_chart_export"),
            (
                "Observe export revision, left | right labels and legend colors.",
                "Read rendered label evidence without editing.",
            ),
            (CHART,),
        ),
        Tool(
            "compare",
            ("compare_axis_label_pairs", "check_swapped_axis_titles"),
            (
                "Compare same-revision label pairs in left | right order.",
                "Check an expected and observed pair for swapped titles.",
            ),
            (
                Parameter(("configured", "expected_titles")),
                Parameter(("rendered", "observed_titles")),
            ),
        ),
    ),
    tasks=(
        Task(
            "source_only",
            (
                (
                    User(
                        (
                            "What input column and stored unit feed {series} in {chart}? No axis lookup.",
                            "Read the source binding for {chart}'s {series} series, not the rendered label.",
                            "Find {series}'s column in {chart} and tell me the unit at source.",
                        )
                    ),
                    SOURCE,
                    Assistant(("{series} reads {src.column}, stored in {src.unit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "axis_spec",
            (
                (
                    User(
                        (
                            "Read {chart}'s current axis specification and their plot units, not the export.",
                            "For {chart}, what does the current plot spec say each axis measures?",
                            "List the configured dual-axis titles and units for {chart}.",
                        )
                    ),
                    AXES,
                    Assistant(
                        (
                            "{spec.revision}: left/right titles {spec.labels}; units {spec.left_unit} / {spec.right_unit}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "observed_export",
            (
                (
                    User(
                        (
                            "Read the left/right titles in {chart}'s actual export, including the revision.",
                            "Tell me which axis titles are visible in the saved render for {chart}; don't infer anything from color.",
                            "What does the exported {chart} actually print on its axes, and which revision is it?",
                        )
                    ),
                    EXPORT,
                    Assistant(
                        ("Export {out.revision} reads left | right: {out.labels}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "resolved_binding",
            (
                (
                    BINDING,
                    SOURCE,
                    ROUTE,
                    AXES,
                    Assistant(
                        (
                            "{series} reads {src.column} ({src.unit}) and plots on the {routing.slot} axis in {plot_unit}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, routed=True),
        ),
        Task(
            "unknown_binding",
            (
                (
                    BINDING,
                    SOURCE,
                    ROUTE,
                    Assistant(
                        (
                            "{series} reads {src.column} ({src.unit}). Its axis routing is unrecorded, so side and plot unit remain unknown.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, routed=False),
        ),
        Task(
            "verify_same_revision",
            (
                (
                    VERIFY,
                    EXPORT,
                    AXES,
                    Call(
                        "compare", configured="{spec.labels}", rendered="{out.labels}"
                    ),
                    Assistant(
                        (
                            "Revision {out.revision}: {result}. Expected {spec.labels}; rendered {out.labels}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, current=True),
        ),
        Task(
            "verify_version_drift",
            (
                (
                    VERIFY,
                    EXPORT,
                    AXES,
                    Assistant(
                        (
                            "Export {out.revision} and current spec {spec.revision} differ in revision. Don't use these titles to certify a match or swap.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, current=False),
        ),
        Task(
            "hold_unbound_edit",
            (
                (
                    User(
                        (
                            "Change the axis title for the blue line in {chart}; I haven't confirmed the series or new wording.",
                            "Can you relabel the colored line in {chart}? I'm not sure which series or title we meant.",
                            "Fix a legend line's axis label in {chart} but don't assume which line or what its title should say.",
                        )
                    ),
                    EXPORT,
                    Assistant(
                        (
                            "No edit. Export {out.revision} lists {out.legend}; colors don't establish routing. Confirm the series key and proposed title.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "column": (direct_case, _column),
    "route": (direct_case, _route),
    "axes": (direct_case, _axes),
    "export": (direct_case, _export),
    "compare": (direct_case, _compare),
}
