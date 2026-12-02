"""Trace exact import column and expression dependencies without replacing bindings."""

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


_PAIRS = (
    ("item_name", "item_names"),
    ("product_title", "product_titles"),
    ("label_text", "label_text_alt"),
    ("lot_code", "lot_codes"),
)


def _recorded_reads(bindings, columns, field):
    """Simulate read events from the proof renderer's captured configuration."""
    pending, reads, blocked = [field], set(), False
    while pending:
        kind, value = bindings[pending.pop()]
        if kind == "calc":
            pending.extend(value)
        elif kind == "map":
            if value not in columns:
                blocked = True
            else:
                reads.add(value)
    return reads, blocked


def _records():
    rng = Random(5127)
    jobs, templates, proofs = {}, {}, {}
    for job, template, proof in zip(
        *(rng.sample(range(1000, 9999), 240) for _ in range(3))
    ):
        job, template, proof = f"J{job}", f"T{template}", f"P{proof}"
        primary, neighbor = rng.choice(_PAIRS)
        secondary = rng.choice(("sku", "batch", "ref"))
        columns = set(rng.sample((primary, secondary), rng.choice((1, 2, 2, 2)))) | {
            neighbor
        }
        bindings = {
            "Brand": ("literal", rng.choice(("Aster", "Firth", "Cove", "Reed"))),
            "Title": ("map", rng.choice((primary, primary, primary, None))),
            "Code": ("map", rng.choice((secondary, secondary, secondary, None))),
            "Tag": ("calc", rng.choice((("Brand", "Title"), ("Brand", "Code")))),
            "Panel": ("calc", rng.choice((("Tag", "Code"), ("Tag", "Title")))),
        }
        jobs[job] = template
        templates[template] = bindings, columns, proof, (primary, neighbor, secondary)
        # A saved render proof may come from a stale binding or header snapshot.
        proof_bindings = bindings.copy()
        if rng.random() < 0.3:
            proof_bindings["Title"] = "map", neighbor
        proof_columns = columns if rng.random() < 0.8 else columns - {secondary}
        proofs[proof] = (
            template,
            {
                field: _recorded_reads(proof_bindings, proof_columns, field)
                for field in proof_bindings
            },
        )
    return jobs, templates, proofs


_JOBS, _TEMPLATES, _PROOFS = _records()


def _join(items):
    return ", ".join(items) or "none"


def _lookup(job):
    return {"template": _JOBS[job]}


def _definition(kind, value):
    if kind == "calc":
        return f"join({', '.join(value)})"
    if kind == "literal":
        return f"literal {value!r}"
    return f"column {value}" if value is not None else "no mapping"


def _bindings(template):
    bindings, columns, _, _ = _TEMPLATES[template]
    specs = "; ".join(
        f"{field}={_definition(*binding)}" for field, binding in bindings.items()
    )
    return f"Headers: {_join(sorted(columns))}. Direct definitions: {specs}"


def _sources(field, bindings):
    kind, value = bindings[field]
    if kind == "literal":
        return set(), set()
    if kind == "map":
        return ({value}, set()) if value is not None else (set(), {field})
    columns, unmapped = set(), set()
    for child in value:
        child_columns, child_unmapped = _sources(child, bindings)
        columns.update(child_columns)
        unmapped.update(child_unmapped)
    return columns, unmapped


def _issues(expected, unmapped, actual_headers):
    issues = [f"unmapped {_join(sorted(unmapped))}"] if unmapped else []
    missing = expected - actual_headers
    if missing:
        issues.append(f"missing header {_join(sorted(missing))}")
    return issues


def _trace(template):
    bindings, headers, _, _ = _TEMPLATES[template]
    entries = []
    for field, binding in bindings.items():
        expected, unmapped = _sources(field, bindings)
        parts = [_definition(*binding)]
        if binding[0] == "calc":
            parts.append(f"source columns {_join(sorted(expected))}")
        parts += _issues(expected, unmapped, headers)
        entries.append(f"{field}: {' / '.join(parts)}")
    return "; ".join(entries)


def _impact(template, column):
    bindings, columns, _, _ = _TEMPLATES[template]
    direct = [field for field, spec in bindings.items() if spec == ("map", column)]
    transitive = [
        field
        for field, (kind, _) in bindings.items()
        if kind == "calc" and column in _sources(field, bindings)[0]
    ]
    presence = "in import" if column in columns else "not in import"
    return (
        f"{column} ({presence}): direct {_join(direct)}; downstream {_join(transitive)}"
    )


def _compare(template, proof):
    owner, observed = _PROOFS[proof]
    if template != owner:
        return "proof belongs to a different template"
    bindings, columns, _, _ = _TEMPLATES[template]
    differences = []
    for field in bindings:
        expected, unmapped = _sources(field, bindings)
        reads = expected & columns
        blocked = bool(unmapped or expected - columns)
        seen, stopped = observed[field]
        if (reads, blocked) != (seen, stopped):
            forecast = _join(sorted(reads)) + (" (blocked)" if blocked else "")
            actual = _join(sorted(seen)) + (" (blocked)" if stopped else "")
            differences.append(f"{field}: expected {forecast}, proof {actual}")
    return (
        "; ".join(differences)
        if differences
        else "proof reads and blocked fields match the lineage"
    )


def _cases(rng, count, *, verify=False):
    for index, job in enumerate(rng.sample(tuple(_JOBS), count)):
        template = _JOBS[job]
        _, _, proof, candidates = _TEMPLATES[template]
        if verify and index < count // 5:
            proof = rng.choice(tuple(other for other in _PROOFS if other != proof))
        yield {
            "job": job,
            "template": template,
            "proof": proof,
            "column": rng.choice(candidates),
        }


J = Parameter(("job", "print_ticket"))
T = Parameter(("template", "label_template"))
C = Parameter(("column", "header"))
P = Parameter(("proof", "renderer_log"))
SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("lookup", _lookup),
        ("bindings", _bindings),
        ("trace", _trace),
        ("impact", _impact),
        ("compare", _compare),
    )
}

SCHEMA = Schema(
    id="print_label_template_field_source_lineage",
    offer_all_tools=True,
    tools=(
        Tool(
            "lookup",
            ("find_label_template", "read_job_template_ref"),
            (
                "Find the template on a print ticket.",
                "Read the active label template ID for a job.",
            ),
            (J,),
        ),
        Tool(
            "bindings",
            ("inspect_direct_bindings", "list_header_bindings"),
            (
                "Show direct field definitions and import headers.",
                "Read bindings and headers without following expressions.",
            ),
            (T,),
        ),
        Tool(
            "trace",
            ("trace_label_sources", "preview_field_lineage"),
            (
                "Expand the source lineage of every field without changing the template.",
                "Trace literals, mappings and expressions through to underlying columns.",
            ),
            (T,),
        ),
        Tool(
            "impact",
            ("preview_column_dependents", "find_exact_column_impact"),
            (
                "Report direct and transitive users of an exact column.",
                "Preview which fields depend on a given header.",
            ),
            (T, C),
        ),
        Tool(
            "compare",
            ("compare_renderer_reads", "verify_lineage_proof"),
            (
                "Compare recorded proof reads and blocks with expected lineage.",
                "Check source lineage against a saved renderer log.",
            ),
            (T, P),
        ),
    ),
    tasks=(
        Task(
            "ticket_lineage",
            (
                (
                    User(
                        (
                            "On {job}, trace every field back to its source, including any gaps. Don't replace anything.",
                            "Show me how the label template on {job} gets its values, including expression dependencies.",
                            "Preview all the field sources for {job}. Keep the existing mappings untouched.",
                        )
                    ),
                    Call("lookup", job="{job}", save_as="refs"),
                    Call("trace", template="{refs.template}"),
                    Assistant(("Read-only lineage for {refs.template}: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "template_lineage",
            (
                (
                    User(
                        (
                            "Trace each field to its ultimate source in {template}; keep the template unchanged.",
                            "For {template}, follow the calculations back through mapped columns and literals. Flag unresolved sources.",
                            "Preview the whole source lineage of {template}, not just the immediate definitions.",
                        )
                    ),
                    Call("trace", template="{template}"),
                    Assistant(("Source lineage: {result}. Nothing replaced.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_input_contract",
            (
                (
                    User(
                        (
                            "Show the import headers and direct field definitions on {template}. Don't expand the calculations.",
                            "Read the input header list and immediate template bindings for {template}.",
                            "What column names and field definitions are configured on {template}? Just the raw setup.",
                        )
                    ),
                    Call("bindings", template="{template}"),
                    Assistant(("{result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "trace_column_impact",
            (
                (
                    User(
                        (
                            "If exact header {column} changed, which fields of {template} would be affected directly or downstream? Preview only.",
                            "Find the consumers of {column} in {template}, including calculated fields. Don't touch the mapping.",
                            "Is {column} actually used in {template}? Check exact spelling and follow transitive dependencies.",
                        )
                    ),
                    Call("impact", template="{template}", column="{column}"),
                    Assistant(("Column impact: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_renderer_proof",
            (
                (
                    User(
                        (
                            "Check whether renderer log {proof} agrees with the expected source lineage of {template}.",
                            "Compare {template} with proof {proof}; report fields that read a different column or blocked unexpectedly.",
                            "Did {proof} use the columns that {template} would predict? Verify without updating bindings.",
                        )
                    ),
                    Call("compare", template="{template}", proof="{proof}"),
                    Assistant(("Renderer proof: {result}.",)),
                ),
            ),
            partial(_cases, verify=True),
        ),
    ),
)
