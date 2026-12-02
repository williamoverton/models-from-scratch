"""Reconcile table, chart, and spoken values only by exact category label."""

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


CHANNELS = ("table", "chart", "spoken")
PLANS = (
    ((), ()),
    (("table",), ()),
    (("chart",), ("spoken",)),
    (("spoken",), ("table",)),
    ((), ("chart",)),
    ((), ("table", "spoken")),
    (("table", "spoken"), ()),
)


def _fixtures():
    rng = Random(41527)
    editions, exports = {}, {}
    for labels, unit, measure in (
        (
            ("Open", "Open Studio"),
            "visits",
            "check-ins during opening hours, including repeat visits",
        ),
        (("Repair", "Repair Plus"), "kits", "kits handed out, excluding reserve stock"),
        (
            ("North", "North Annex"),
            "entries",
            "entries accepted at intake, not those shortlisted",
        ),
        (
            ("Youth", "Youth Team"),
            "slots",
            "bookable slots, including those left unfilled",
        ),
    ):
        for changed, absent in PLANS:
            for _ in range(10):
                document, *refs = (f"{rng.getrandbits(48):012x}" for _ in range(4))
                values = dict(zip(labels, rng.sample(range(9, 49), 2)))
                focus = rng.choice(labels)
                editions[document] = (dict(zip(CHANNELS, refs)), unit, measure)
                for channel, ref in zip(CHANNELS, refs):
                    rows = {}
                    for label in rng.sample(labels, 2):
                        if label == focus and channel in absent:
                            continue
                        offset = (
                            rng.randint(1, 5)
                            if label == focus and channel in changed
                            else 0
                        )
                        rows[label] = values[label] + offset
                    exports[ref] = rows
    return editions, exports


EDITIONS, EXPORTS = _fixtures()


def _index(document):
    refs, unit, _ = EDITIONS[document]
    return {**refs, "unit": unit}


def _read_rows(ref):
    return {
        "values": "; ".join(
            f"{label}: {value}" for label, value in EXPORTS[ref].items()
        )
    }


def _spoken(ref):
    narration = ". ".join(
        f"For {label}, the count is {value}" for label, value in EXPORTS[ref].items()
    )
    return {"text": f"{narration}."}


def _measure(document):
    _, unit, measure = EDITIONS[document]
    return {"definition": f"{unit}: {measure}"}


def _compare(refs):
    readings = {channel: EXPORTS[ref] for channel, ref in refs.items()}
    labels = sorted(set().union(*(rows.keys() for rows in readings.values())))
    findings = []
    for label in labels:
        known = {
            channel: rows[label] for channel, rows in readings.items() if label in rows
        }
        missing = [channel for channel in CHANNELS if channel not in known]
        values = set(known.values())
        if len(values) > 1:
            counts = ", ".join(f"{channel} {value}" for channel, value in known.items())
            finding = f"{label}: disagreement ({counts})"
        elif missing:
            sources = " and ".join(known)
            finding = f"{label}: {sources} report{'s' if len(known) == 1 else ''} {next(iter(values))}"
        else:
            finding = f"{label}: all three agree on {next(iter(values))}"
        if missing:
            finding += f"; no exact entry in {' or '.join(missing)}"
        findings.append(f"{finding}.")
    return " ".join(findings)


def _cases(rng, count):
    for document in rng.sample(tuple(EDITIONS), count):
        refs, _, _ = EDITIONS[document]
        yield {"document": document, **refs, "finding": _compare(refs)}


def _read_task(tool, prompts, reply):
    trace = (User(prompts), Call(tool, ref="{" + tool + "}"), Assistant((reply,)))
    return Task(tool, (trace,), _cases)


AUDIT = User(
    (
        "Do the screen-reader table, plotted marks and spoken summary agree for document {document}? Match exact labels.",
        "Compare the three accessibility surfaces for {document} by category; report disagreements and gaps without editing.",
        "Check table, chart and spoken counts in {document}. Don't treat a similar category name as the same one.",
    )
)

DOCUMENT = Parameter(("document", "infographic_ref"))
REF = Parameter(("ref", "export_id"))

SCHEMA = Schema(
    "makers_infographic_screenreader_table_chart_parity",
    (
        Tool(
            "index",
            ("edition_exports", "parity_sources"),
            (
                "Get the table, chart, and spoken export refs for the same edition.",
                "Locate the three comparison records for a document.",
            ),
            (DOCUMENT,),
        ),
        Tool(
            "table",
            ("screenreader_rows", "read_accessible_table"),
            (
                "Read exact category labels and counts exposed in the accessible table.",
                "Retrieve the rendered accessibility-table rows.",
            ),
            (REF,),
        ),
        Tool(
            "chart",
            ("observed_chart_marks", "plot_readback"),
            (
                "Read category labels and values observed on the plotted marks.",
                "Look up the rendered chart readings.",
            ),
            (REF,),
        ),
        Tool(
            "spoken",
            ("spoken_transcript", "read_narration"),
            (
                "Read the saved transcript of the spoken summary.",
                "Get what the voice track actually says.",
            ),
            (REF,),
        ),
        Tool(
            "measure",
            ("count_definition", "measurement_note"),
            (
                "Read the metric's counting rule for a document.",
                "Find what the documented unit counts.",
            ),
            (DOCUMENT,),
        ),
    ),
    (
        Task(
            "audit",
            (
                (
                    AUDIT,
                    Call("index", document="{document}", save_as="index"),
                    Call("table", ref="{index.table}", save_as="table_obs"),
                    Call("chart", ref="{index.chart}", save_as="chart_obs"),
                    Call("spoken", ref="{index.spoken}"),
                    Assistant(("In {index.unit}: {finding}",)),
                ),
            ),
            _cases,
        ),
        _read_task(
            "table",
            (
                "What rows does accessible table {table} expose?",
                "Read table export {table} as seen by the screen reader.",
                "Give me the labels and values in {table}, not what the chart shows.",
            ),
            "Table: {result.values}.",
        ),
        _read_task(
            "chart",
            (
                "Read off the plotted categories and values from chart export {chart}.",
                "Show the observed marks for {chart}; don't substitute table values.",
                "What numbers are visible on the plotted marks in {chart}?",
            ),
            "Chart: {result.values}.",
        ),
        _read_task(
            "spoken",
            (
                "Quote the spoken summary saved as {spoken}.",
                "What exactly does the narration say in export {spoken}?",
                "Show the transcript for track {spoken}, without correcting it.",
            ),
            "“{result.text}”",
        ),
        Task(
            "measure",
            (
                (
                    User(
                        (
                            "Before changing any labels on {document}, what does the metric actually count?",
                            "What is included in the counting rule for {document}? Don't edit it.",
                            "Look up the definition of the unit used on {document}, not its values.",
                        )
                    ),
                    Call("measure", document="{document}"),
                    Assistant(("{result.definition}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "table": (direct_case, _read_rows),
    "chart": (direct_case, _read_rows),
    "spoken": (direct_case, _spoken),
    "measure": (direct_case, _measure),
}
