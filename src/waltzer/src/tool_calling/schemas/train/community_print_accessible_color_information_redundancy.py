"""Audit category distinctions using labels observed in each accessible output."""

from functools import partial
from itertools import combinations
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


_CATEGORIES = (
    ("open", "limited", "closed"),
    ("step-free", "ramp needed", "stairs"),
    ("free", "concession", "full fare"),
    ("drop-off", "pickup", "both"),
    ("staff only", "public", "escorted"),
    ("recycle", "compost", "landfill"),
)
_OUTPUTS = ("large-print", "map insert", "screen PDF", "foldout", "counter card")
_CELLS = ("top", "middle", "bottom")
_LABELS = ("A", "B", "C", "Info", "See desk", "-")


def _fixtures():
    rng = Random(66951)
    legends, observed, planned, inks, current, cases = {}, {}, {}, {}, {}, []
    for i in rng.sample(range(10000, 99999), 750):
        job = f"J{i}"
        first, second = rng.sample(_OUTPUTS, 2)
        categories = dict(zip(rng.sample(_CELLS, 3), rng.choice(_CATEGORIES)))
        legends[job] = categories
        current[job] = {first: str(rng.randint(2, 12)), second: str(rng.randint(2, 12))}
        for output in (first, second):
            key = job, output
            inks[key] = dict(
                zip(
                    rng.sample(_CELLS, 3),
                    rng.sample(("teal", "blue", "green", "amber", "red", "violet"), 3),
                )
            )
            baseline = rng.sample(_LABELS[:-1], 3)
            if rng.randrange(4) == 0:
                baseline[rng.randrange(3)] = "-"
            actual = baseline.copy()
            mode = rng.randrange(5)
            a, b = rng.sample(range(3), 2)
            if mode == 1:
                actual[a] = actual[b] = "-"
            elif mode == 2:
                actual[a] = actual[b]
            elif mode == 3:
                actual[:] = [rng.choice(("-", "Info"))] * 3
            elif mode == 4:
                actual[a], actual[b] = actual[b], actual[a]
            planned[key] = dict(zip(_CELLS, baseline))
            observed[key] = {
                cell: actual[_CELLS.index(cell)] for cell in rng.sample(_CELLS, 3)
            }
        cases.append(dict(job=job, output=first, other=second))
    return legends, observed, planned, inks, current, cases


_LEGENDS, _OBSERVED, _PLANNED, _INKS, _CURRENT, _CASES = _fixtures()


def _pairs(job, output):
    readings = _OBSERVED[job, output]
    categories = _LEGENDS[job]
    collapsed = [
        f"{categories[a]} vs {categories[b]}"
        for a, b in combinations(_CELLS, 2)
        if readings[a] == readings[b]
    ]
    return "; ".join(collapsed) if collapsed else "none"


def _cases(rng, count, *, intent=None):
    for case in rng.sample(_CASES, count):
        job, output = case["job"], case["output"]
        if intent == "loss":
            case = dict(
                case, lost=_pairs(job, output), other_lost=_pairs(job, case["other"])
            )
        elif intent == "compare":
            expected, seen = _PLANNED[job, output], _OBSERVED[job, output]
            changed = [
                f"{cell}: {expected[cell]} → {seen[cell]}"
                for cell in _CELLS
                if expected[cell] != seen[cell]
            ]
            case = dict(case, differences="; ".join(changed) if changed else "none")
        yield case


def _line(values):
    return "; ".join(f"{cell}={label}" for cell, label in values.items())


def _legend(job):
    return {"meanings": _line(_LEGENDS[job])}


def _labels(job, output):
    return {"labels": _line(_OBSERVED[job, output]), "revision": _CURRENT[job][output]}


def _plan(job, output):
    return {"labels": _line(_PLANNED[job, output])}


def _inks(job, output):
    return {"colors": _line(_INKS[job, output])}


def _versions(job):
    return {"outputs": _line(_CURRENT[job])}


JOB = Parameter(("job", "artwork_job"))
OUTPUT = Parameter(("output", "proof_format"))
LEGEND = Call("legend", job="{job}", save_as="legend")
LABELS = Call("labels", job="{job}", output="{output}", save_as="seen")
PLAN = Call("plan", job="{job}", output="{output}", save_as="planned")
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("legend", _legend),
        ("labels", _labels),
        ("plan", _plan),
        ("inks", _inks),
        ("versions", _versions),
    )
}
SCHEMA = Schema(
    "community_print_accessible_color_information_redundancy",
    (
        Tool(
            "legend",
            ("read_category_key", "get_cell_meanings"),
            ("Read intended categories by cell.", "Find what each legend cell means."),
            (JOB,),
        ),
        Tool(
            "labels",
            ("inspect_output_labels", "read_mono_proof_text"),
            (
                "Read labels at each cell without color; '-' is blank.",
                "Inspect the issued proof's visible cell labels; '-' means none.",
            ),
            (JOB, OUTPUT),
        ),
        Tool(
            "plan",
            ("read_label_spec", "planned_legend_text"),
            (
                "Read planned label text by cell; '-' is blank.",
                "Get the specified noncolor labels, not the rendered ones.",
            ),
            (JOB, OUTPUT),
        ),
        Tool(
            "inks",
            ("read_print_colors", "get_cell_inks"),
            (
                "Read rendered ink colors by cell.",
                "List the proof's color assignments, not its labels.",
            ),
            (JOB, OUTPUT),
        ),
        Tool(
            "versions",
            ("list_output_revisions", "read_issued_formats"),
            (
                "List issued proof revisions by output.",
                "Find which revision is issued for each format.",
            ),
            (JOB,),
        ),
    ),
    (
        Task(
            "compare_outputs",
            (
                (
                    User(
                        (
                            "For {job}, which category pairs can't be told apart by their labels on {output} and on {other}? Ignore ink colors; '-' is blank.",
                            "Audit {job}'s {output} and {other} separately. Without color, list each pair whose cell labels are identical or both blank.",
                            "On {job}, strip color from {output} and {other} in the review. Which categories become indistinguishable by label in each?",
                        )
                    ),
                    LEGEND,
                    LABELS,
                    Call("labels", job="{job}", output="{other}", save_as="second"),
                    Assistant(
                        (
                            "Category distinctions lost — {output}: {lost}. {other}: {other_lost}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="loss"),
        ),
        Task(
            "audit_one_output",
            (
                (
                    User(
                        (
                            "Which distinctions disappear in {job}'s {output} if I can only use the cell labels?",
                            "Ignore ink on {job}'s {output}. List pairs of categories shown with the same label or both unlabeled.",
                            "Report category pairs that {output} of {job} doesn't separate without color; assess the issued proof, not the label plan.",
                        )
                    ),
                    LABELS,
                    LEGEND,
                    Assistant(("Category distinctions lost on {output}: {lost}.",)),
                ),
            ),
            partial(_cases, intent="loss"),
        ),
        Task(
            "verify_label_plan",
            (
                (
                    User(
                        (
                            "Does the issued {output} of {job} match its label spec? Point out differences by cell.",
                            "Compare planned against visible label text on {job}'s {output}. Where do they disagree?",
                            "Verify the printed labels on {job}'s {output} against the written spec, cell by cell.",
                        )
                    ),
                    PLAN,
                    LABELS,
                    Assistant(
                        (
                            "Changes from spec to proof r{seen.revision}: {differences}. ('-' is blank.)",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="compare"),
        ),
        Task(
            "key_only",
            (
                (
                    User(
                        (
                            "What does each legend cell of {job} mean?",
                            "Give me {job}'s category key by cell, not what's printed on it.",
                            "For {job}, map top, middle and bottom legend cells to their intended categories.",
                        )
                    ),
                    LEGEND,
                    Assistant(("Intended meanings: {legend.meanings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_text",
            (
                (
                    User(
                        (
                            "Read the labels actually printed in {job}'s {output}.",
                            "Which label is visible at each cell of {job}'s {output} without color?",
                            "Transcribe {job}'s {output} cell labels without judging them.",
                        )
                    ),
                    LABELS,
                    Assistant(
                        ("Observed at r{seen.revision} ('-' is blank): {seen.labels}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "ink_assignments",
            (
                (
                    User(
                        (
                            "Which ink color appears at each legend cell of {job}'s {output}?",
                            "Read color assignments for {job}'s {output}, not label text.",
                            "For the {output} proof of {job}, tell me the colors by cell.",
                        )
                    ),
                    Call("inks", job="{job}", output="{output}"),
                    Assistant(("Ink by cell: {result.colors}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "issued_formats",
            (
                (
                    User(
                        (
                            "What are the issued output revisions for {job}?",
                            "List {job}'s formats and the revision issued for each.",
                            "Which revisions are current in the proof set for {job}?",
                        )
                    ),
                    Call("versions", job="{job}"),
                    Assistant(("Issued output revisions: {result.outputs}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
