"""Preflight variable text without altering source values."""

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


_VALUES = (
    ("Lime", "Copper Tray", "Dried Sage", "Beeswax"),
    ("Flax", "Canvas Tote", "Yellow Ochre", "Rosemary"),
    ("Soap", "Glass Bowl", "Lavender Oil", "Buckwheat"),
    ("Clove", "Wicker Box", "Ground Cumin", "Peppermint"),
)


def _records():
    rng = Random(9513)
    jobs, layouts, proofs = {}, {}, {}
    for job, layout, proof in zip(
        *(rng.sample(range(1000, 9999), 240) for _ in range(3))
    ):
        job, layout, proof = f"J{job}", f"F{layout}", f"P{proof}"
        limit, lines, space = (
            rng.choice((23, 26, 29)),
            rng.choice((1, 2)),
            rng.choice((2, 3)),
        )
        values = list(rng.choice(_VALUES))
        rng.shuffle(values)
        rows, observations = {}, {}
        for index, value in enumerate(values, 1):
            row = f"r{index}"
            advances = tuple(
                sum(rng.choice((3, 4, 5)) for _ in word) for word in value.split()
            )
            # A missing metric and a physical proof discrepancy are separate events.
            visible = tuple(
                None if rng.random() < 0.12 else width for width in advances
            )
            rows[row] = value, visible
            actual = tuple(width + rng.choice((0, 0, 0, 6)) for width in advances)
            unbroken = sum(actual) + (len(actual) - 1) * space
            if (
                len(actual) == 2
                and unbroken > limit
                and lines == 2
                and rng.random() < 0.85
            ):
                observations[row] = 2, max(actual)
            else:
                observations[row] = 1, unbroken
        jobs[job] = layout
        layouts[layout] = limit, lines, space, rows, proof
        proofs[proof] = layout, observations
    return jobs, layouts, proofs


_JOBS, _LAYOUTS, _PROOFS = _records()


def _lookup(job):
    return {"layout": _JOBS[job]}


def _rules(layout):
    limit, lines, space, _, _ = _LAYOUTS[layout]
    wrap = "word wrap allowed" if lines > 1 else "word wrap forbidden"
    return f"{limit} mm per line; {lines} line(s); space {space} mm; {wrap}; no value edits"


def _metrics(layout):
    _, _, space, rows, _ = _LAYOUTS[layout]
    entries = "; ".join(
        f"{row} {value}: {','.join('?' if width is None else str(width) for width in widths)}"
        for row, (value, widths) in rows.items()
    )
    return (
        f"Word widths in mm, in reading order (? = missing); space {space}: {entries}"
    )


def _fit(widths, limit, lines, space):
    missing = None in widths
    # Treat unknown widths as zero only to prove a lower bound on overflow.
    minimums = tuple(0 if width is None else width for width in widths)
    if max(minimums) > limit:
        return "truncation risk", missing
    used, current = 1, minimums[0]
    for width in minimums[1:]:
        if current + space + width > limit:
            used += 1
            current = width
        else:
            current += space + width
    if used > lines:
        return "truncation risk", missing
    return (
        "unmeasured" if missing else "wrap allowed" if used > 1 else "fits"
    ), missing


def _preview(layout):
    limit, lines, space, rows, _ = _LAYOUTS[layout]
    entries = []
    for row, (value, widths) in rows.items():
        state, missing = _fit(widths, limit, lines, space)
        note = (
            " (missing metrics too)" if missing and state == "truncation risk" else ""
        )
        entries.append(f"{row} {value}: {state}{note}")
    return "; ".join(entries)


def _compare(layout, proof):
    owner, observed = _PROOFS[proof]
    if owner != layout:
        return "proof is from a different layout"
    limit, lines, space, rows, _ = _LAYOUTS[layout]
    entries = []
    for row, (_, widths) in rows.items():
        expected, missing = _fit(widths, limit, lines, space)
        used, longest = observed[row]
        actual = (
            "truncation risk"
            if used > lines or longest > limit
            else "wrap allowed"
            if used > 1
            else "fits"
        )
        if expected == "unmeasured":
            entries.append(f"{row} has no metric forecast")
        elif expected != actual:
            note = " despite missing metrics" if missing else ""
            entries.append(
                f"{row} forecast {expected}{note}, proof {actual} ({used} line(s), {longest} mm)"
            )
        elif missing:
            entries.append(
                f"{row} proof agrees on truncation risk despite missing metrics"
            )
    return "; ".join(entries) if entries else "all row classifications agree"


def _cases(rng, count, *, verify=False):
    for index, job in enumerate(rng.sample(tuple(_JOBS), count)):
        layout = _JOBS[job]
        proof = _LAYOUTS[layout][4]
        if verify and index < count // 5:
            proof = rng.choice(tuple(other for other in _PROOFS if other != proof))
        yield {"job": job, "layout": layout, "proof": proof}


J = Parameter(("job", "print_ticket"))
L = Parameter(("layout", "field_layout"))
P = Parameter(("proof", "sample_run"))
SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("lookup", _lookup),
        ("rules", _rules),
        ("metrics", _metrics),
        ("preview", _preview),
        ("compare", _compare),
    )
}

SCHEMA = Schema(
    id="print_label_variable_field_fit",
    offer_all_tools=True,
    tools=(
        Tool(
            "lookup",
            ("find_field_layout", "job_layout_ref"),
            (
                "Find the field layout ID on a job.",
                "Read a print ticket's variable text layout reference.",
            ),
            (J,),
        ),
        Tool(
            "rules",
            ("read_overflow_rules", "get_text_box_caps"),
            (
                "Read width, line limit and wrap permission.",
                "List the text box limits and overflow policy.",
            ),
            (L,),
        ),
        Tool(
            "metrics",
            ("list_word_widths", "read_row_metrics"),
            (
                "Read original row text and measured widths.",
                "List word widths and missing metrics for each row.",
            ),
            (L,),
        ),
        Tool(
            "preview",
            ("preview_row_fit", "preflight_variable_text"),
            (
                "Classify each row using metrics and permitted wrap.",
                "Preview fit or overflow without editing values.",
            ),
            (L,),
        ),
        Tool(
            "compare",
            ("compare_fit_proof", "audit_proof_line_fit"),
            (
                "Compare predicted fit with independently observed proof geometry.",
                "Check if a proof validates the per-row preflight.",
            ),
            (L, P),
        ),
    ),
    tasks=(
        Task(
            "ticket_preflight",
            (
                (
                    User(
                        (
                            "Preview which product values on job {job} fit the label as-is or with permitted wrap. Flag anything uncertain or at risk; don't edit.",
                            "Preflight the variable field for {job}, row by row. Keep the supplied text untouched.",
                            "What will fit in the label field on {job}? Show normal fit, allowed wrap, missing widths and clipping risk as applicable.",
                        )
                    ),
                    Call("lookup", job="{job}", save_as="refs"),
                    Call("preview", layout="{refs.layout}"),
                    Assistant(("Preview only — no text rewritten: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "layout_preflight",
            (
                (
                    User(
                        (
                            "Classify fit by row for layout {layout} without changing any product text.",
                            "For {layout}, where can I keep one line, where can I wrap, and which rows need review?",
                            "Give me a read-only fit and overflow preview for the rows in {layout}.",
                        )
                    ),
                    Call("preview", layout="{layout}"),
                    Assistant(("Preview: {result}. Source values are unchanged.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_widths",
            (
                (
                    User(
                        (
                            "Show the source values and word widths for {layout}; don't classify fit.",
                            "What measured widths do we have for each row in {layout}? Include gaps in the metrics.",
                            "Pull the raw word measurements for the variable text layout {layout}.",
                        )
                    ),
                    Call("metrics", layout="{layout}"),
                    Assistant(("{result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_policy",
            (
                (
                    User(
                        (
                            "What width and wrap limits are configured on {layout}? I just need the rules.",
                            "Can layout {layout} wrap? Give me the box and line limits too.",
                            "Read the overflow policy for {layout}; don't evaluate individual rows.",
                        )
                    ),
                    Call("rules", layout="{layout}"),
                    Assistant(("Layout limits: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_printed_proof",
            (
                (
                    User(
                        (
                            "Does proof {proof} agree with the fit preview for {layout}? Call out any rows we can't verify.",
                            "Check the measured proof {proof} against the expected line fit for {layout}.",
                            "Compare proof {proof} to the preflight for {layout}, without editing values.",
                        )
                    ),
                    Call("compare", layout="{layout}", proof="{proof}"),
                    Assistant(("Proof comparison: {result}.",)),
                ),
            ),
            partial(_cases, verify=True),
        ),
    ),
)
