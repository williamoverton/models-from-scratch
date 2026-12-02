"""Compare an infographic's alt text with a reader question and independent chart data."""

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
    rng = Random(43697)
    sheets, edits = {}, {}
    for category_pair, unit in (
        (("Wood", "Metal"), "pieces"),
        (("Sewing", "Printing"), "sessions"),
        (("North", "South"), "entries"),
        (("Paper", "Clay"), "kits"),
    ):
        for mode in (
            "complete",
            "values",
            "gap",
            "wrong_value",
            "wrong_gap",
            "wrong_lead",
            "missing",
        ):
            for _ in range(12):
                first, second = rng.sample(category_pair, 2)
                chart_first, chart_second = rng.sample(category_pair, 2)
                leader, other = rng.sample(category_pair, 2)
                high = rng.randint(13, 39)
                gap = rng.randint(1, 12)
                counts = {leader: high, other: high - gap}
                key, chart, alt = (f"{rng.getrandbits(48):012x}" for _ in range(3))
                if mode == "missing":
                    claims = None
                elif mode == "gap":
                    claims = {"lead": leader, "gap": gap}
                else:
                    claims = counts.copy()
                    if mode == "wrong_value":
                        claims[rng.choice(category_pair)] += 1
                    if mode != "values":
                        claims.update(
                            lead=other if mode == "wrong_lead" else leader,
                            gap=gap + (mode == "wrong_gap"),
                        )
                sheets[key] = (first, second, unit, chart, alt)
                edits[chart] = (
                    chart_first,
                    chart_second,
                    counts[chart_first],
                    counts[chart_second],
                    unit,
                )
                edits[alt] = (
                    first,
                    second,
                    unit,
                    claims,
                    rng.choice(("writer draft", "copy review", "layout proof")),
                )
    return sheets, edits


SHEETS, RECORDS = _fixtures()


def _brief(sheet):
    first, second, unit, chart, alt = SHEETS[sheet]
    return {
        "question": f"How many {unit} for {first} and {second}, and who has how many more?",
        "plot": chart,
        "copy": alt,
    }


def _text(copy):
    first, second, unit, claims, _ = RECORDS[copy]
    if claims is None:
        return {"text": "not filed"}
    parts = []
    if first in claims:
        parts.append(
            f"{first}: {claims[first]} {unit}; {second}: {claims[second]} {unit}."
        )
    if "lead" in claims:
        parts.append(f"{claims['lead']} has {claims['gap']} more {unit}.")
    return {"text": " ".join(parts)}


def _plot(plot):
    first, second, left, right, unit = RECORDS[plot]
    return {"values": f"{first} {left}; {second} {right} ({unit})"}


def _stage(copy):
    return {"stage": RECORDS[copy][-1]}


def _scope(sheet):
    first, second, _, _, _ = SHEETS[sheet]
    return {"scope": f"{first} and {second}; no other categories in this panel"}


def _finding(chart, copy):
    first, second, left, right, unit = RECORDS[chart]
    claims = RECORDS[copy][3]
    if claims is None:
        return "No alt text was filed, so coverage cannot be assessed."
    supported, omitted, unsupported = [], [], []
    for category, expected in ((first, left), (second, right)):
        if category not in claims:
            omitted.append(f"{category} count")
        elif claims[category] == expected:
            supported.append(f"{category}: {expected} {unit}")
        else:
            unsupported.append(f"{category}: {claims[category]} (chart: {expected})")
    if "gap" not in claims:
        omitted.extend(("who leads", "by how much"))
    else:
        lead, gap = claims["lead"], claims["gap"]
        chart_lead = first if left > right else second
        chart_gap = abs(left - right)
        if (lead, gap) == (chart_lead, chart_gap):
            supported.append(f"{lead} leads by {gap} {unit}")
        else:
            unsupported.append(
                f"{lead} leads by {gap} {unit} (chart: {chart_lead} by {chart_gap})"
            )
    return " ".join(
        f"{label}: {'; '.join(items)}."
        for label, items in (
            ("Supported", supported),
            ("Omitted", omitted),
            ("Unsupported", unsupported),
        )
        if items
    )


def _cases(rng, count):
    for sheet in rng.sample(tuple(SHEETS), count):
        _, _, _, chart, alt = SHEETS[sheet]
        yield {
            "sheet": sheet,
            "plot": chart,
            "copy": alt,
            "finding": _finding(chart, alt),
        }


def _lookup(tool, field, prompts, reply, *, task_id=None):
    trace = (
        User(prompts),
        Call(tool, **{field: "{" + field + "}"}),
        Assistant((reply,)),
    )
    return Task(task_id or tool, (trace,), _cases)


AUDIT = User(
    (
        "Does the alt text for sheet {sheet} answer its reader question accurately? Review only; don't rewrite it.",
        "Audit sheet {sheet}: what in the current alt text is correct, omitted or unsupported against the chart? No edit.",
        "For sheet {sheet}, check the current description against the chart and the recorded reader question. Leave it as is.",
    )
)

SHEET = Parameter(("sheet", "layout_ref"))
COPY = Parameter(("copy", "alt_ref"))
PLOT = Parameter(("plot", "chart_ref"))

SCHEMA = Schema(
    "makers_infographic_alt_text_question_coverage",
    (
        Tool(
            "brief",
            ("reader_brief", "accessibility_question"),
            (
                "Get the reader question and its linked plot and alt-text references.",
                "Read the question and record links for a sheet.",
            ),
            (SHEET,),
        ),
        Tool(
            "text",
            ("read_alt_text", "alt_copy"),
            (
                "Read verbatim alt text by copy reference.",
                "Fetch the saved image description.",
            ),
            (COPY,),
        ),
        Tool(
            "plot",
            ("plot_values", "chart_data"),
            (
                "Read underlying counts and units for a plot.",
                "Look up numeric chart data.",
            ),
            (PLOT,),
        ),
        Tool(
            "stage",
            ("copy_stage", "editorial_status"),
            (
                "Read the workflow stage of a copy record.",
                "Find where alt copy is in editorial review.",
            ),
            (COPY,),
        ),
        Tool(
            "scope",
            ("panel_scope", "sheet_categories"),
            (
                "List the categories included on a sheet.",
                "Read category boundaries, without counts or copy.",
            ),
            (SHEET,),
        ),
    ),
    (
        Task(
            "audit",
            (
                (
                    AUDIT,
                    Call("brief", sheet="{sheet}", save_as="brief"),
                    Call("text", copy="{brief.copy}", save_as="saved"),
                    Call("plot", plot="{brief.plot}"),
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "text",
            "copy",
            (
                "Quote the current alt text for copy {copy}.",
                "What description is saved at {copy}? Verbatim, please.",
                "Show me copy {copy} as filed, no critique.",
            ),
            "Alt text: {result.text}",
        ),
        _lookup(
            "plot",
            "plot",
            (
                "Give me the actual counts and units for chart {plot}.",
                "Read the numeric source data for plot {plot}, not the caption.",
                "What values does chart {plot} encode?",
            ),
            "{result.values}.",
        ),
        _lookup(
            "stage",
            "copy",
            (
                "Which review stage is copy {copy} in?",
                "Has copy {copy} made it past the writer draft? Look up its stage.",
                "Check the editorial status for alt-copy record {copy}.",
            ),
            "Stage: {result.stage}.",
        ),
        _lookup(
            "scope",
            "sheet",
            (
                "Which categories belong to sheet {sheet}? No counts.",
                "Give me the comparison scope for {sheet}, not the question.",
                "I may need to add a category to {sheet}; first check which ones it covers.",
            ),
            "{result.scope}.",
        ),
        _lookup(
            "text",
            "copy",
            (
                "I want to replace alt text at {copy}, but don't have the new wording. Check the current copy first.",
                "Before we replace {copy}, show me what's saved. I haven't picked replacement text.",
                "Check the current description at {copy}. The replacement hasn't been supplied yet.",
            ),
            "Current alt text: {result.text}\nNo change made. What wording should replace it?",
            task_id="confirm_copy",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "brief": (direct_case, _brief),
    "text": (direct_case, _text),
    "plot": (direct_case, _plot),
    "stage": (direct_case, _stage),
    "scope": (direct_case, _scope),
}
