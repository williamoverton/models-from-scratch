"""Distinguish a poster's editable layout from the press PDF it produced."""

from functools import partial
from hashlib import sha256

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


def _job(job):
    sheet, preset, export, art, room, resolution, rev, edition = sha256(
        job.encode()
    ).digest()[:8]
    width, height = ((297, 420), (420, 594), (500, 700), (594, 841))[sheet % 4]
    minimum = (150, 180, 200)[preset % 3]
    safe = (5, 8, 10)[room % 3]
    source = f"ART-{job[3:]}-{rev % 9 + 1}"
    quality = art % 5
    source_trim = f"{width - 20 if quality == 1 else width}×{height}"
    source_clear = safe - 2 if quality == 2 else safe + room % 7
    source_ppi = (
        minimum - 25 - resolution % 15
        if quality == 3
        else minimum + 10 + resolution % 70
    )
    trim = f"{width}×{height}"
    geometry = (source_trim, source_clear, source_ppi)
    exported = geometry
    if source_trim == trim and source_clear >= safe and source_ppi >= minimum:
        exported = (
            geometry,
            (f"{width + 12}×{height + 12}", source_clear, source_ppi),
            (trim, safe - 3, source_ppi),
            (trim, source_clear, minimum - 20),
        )[export % 4]
    return {
        "spec": f"PS-{job[3:]}-{edition % 4 + 1}",
        "trim": trim,
        "safe": safe,
        "min_ppi": minimum,
        "source": source,
        "geometry": geometry,
        "exported": exported,
    }


def _finding(job, geometry):
    trim, clearance, ppi = geometry
    if trim != job["trim"]:
        return "trim size"
    if clearance < job["safe"]:
        return "safe margins"
    if ppi < job["min_ppi"]:
        return "image resolution"
    return "pass"


def _measurements(geometry):
    trim, clearance, ppi = geometry
    return f"{trim} mm trim; {clearance} mm safe clearance; {ppi} effective PPI"


def _spec(job):
    data = _job(job)
    return {key: data[key] for key in ("spec", "trim", "safe", "min_ppi")}


def _export_check(job):
    data = _job(job)
    return {
        "source": data["source"],
        "spec": data["spec"],
        "finding": _finding(data, data["exported"]),
        "pdf": _measurements(data["exported"]),
    }


def _source_check(source):
    data = _job(f"PT-{source.split('-')[1]}")
    return {
        "finding": _finding(data, data["geometry"]),
        "layout": _measurements(data["geometry"]),
    }


def _reexport(source, spec):
    data = _job(f"PT-{source.split('-')[1]}")
    if (
        source != data["source"]
        or spec != data["spec"]
        or _finding(data, data["geometry"]) != "pass"
    ):
        return {"status": "source or press preset did not qualify"}
    return {
        "file": f"{source}-{spec.rsplit('-', 1)[1]}.pdf",
        "geometry": _measurements(data["geometry"]),
        "status": "replacement staged",
    }


def _source_ticket(source, issue):
    return {
        "ticket": f"LT-{source[4:]}",
        "issue": issue,
        "status": "layout work queued",
    }


def _cases(rng, count, *, branch=None):
    for _ in range(count):
        while True:
            job = f"PT-{rng.randrange(100000, 999999)}"
            data = _job(job)
            source_issue = _finding(data, data["geometry"])
            route = (
                0
                if _finding(data, data["exported"]) == "pass"
                else 1
                if source_issue == "pass"
                else 2
            )
            if branch is None or branch == route:
                yield {"job": job, "revision": data["source"], "issue": source_issue}
                break


JOB = Parameter(("job", "poster_job"))
SOURCE = Parameter(("source", "layout_revision"))
SPEC = Parameter(("spec", "press_preset"))
ISSUE = Parameter(("issue", "layout_problem"))

PREFLIGHT = User(
    (
        "Preflight the PDF for {job}. If it fails, check the exact source. Stage a replacement to spec only if the source passes; otherwise report its fault. No layout edits.",
        "Check the press PDF for {job}. If it fails, inspect its source revision. Re-export to the job spec if the source passes; if not, report the source issue. No layout edits.",
        "Keep a passing PDF on {job}. If it fails, check the exact source. Stage a replacement to spec for an export-only fault; report any source fault without editing.",
    )
)
EXPORT = Call("export_check", job="{job}", save_as="pdf")
SOURCE_CHECK = Call("source_check", source="{pdf.source}", save_as="artwork")

SCHEMA = Schema(
    id="poster_layout_preflight",
    offer_all_tools=True,
    tools=(
        Tool(
            "spec",
            ("read_poster_spec", "get_press_preset"),
            (
                "Read required trim, safe margin and effective PPI.",
                "Get a poster job's trim, clearance and PPI targets.",
            ),
            (JOB,),
        ),
        Tool(
            "export_check",
            ("inspect_poster_pdf", "read_export_geometry"),
            (
                "Check PDF trim, safe clearance and effective PPI. Returns source revision and press preset.",
                "Preflight the PDF and return its geometry, source revision and press preset.",
            ),
            (JOB,),
        ),
        Tool(
            "source_check",
            ("inspect_poster_layout", "check_source_geometry"),
            (
                "Measure trim, safe clearance and effective PPI in an editable revision.",
                "Preflight trim, margins and effective PPI in the layout, not the PDF.",
            ),
            (SOURCE,),
        ),
        Tool(
            "reexport",
            ("stage_poster_reexport", "create_replacement_pdf"),
            (
                "Stage a PDF from a source revision and press preset. No layout edits.",
                "Render a replacement PDF from the named layout and preset without editing the layout.",
            ),
            (SOURCE, SPEC),
        ),
        Tool(
            "source_ticket",
            ("file_layout_ticket", "queue_source_correction"),
            (
                "Queue a correction for a specific layout revision without editing it.",
                "Log a source layout issue. Does not render a PDF.",
            ),
            (SOURCE, ISSUE),
        ),
    ),
    tasks=(
        Task(
            "preflight_01",
            (
                (
                    PREFLIGHT,
                    EXPORT,
                    Assistant(("The current PDF passes: {pdf.pdf}. I kept it as-is.",)),
                ),
            ),
            partial(_cases, branch=0),
        ),
        Task(
            "preflight_02",
            (
                (
                    PREFLIGHT,
                    EXPORT,
                    SOURCE_CHECK,
                    Call("reexport", source="{pdf.source}", spec="{pdf.spec}"),
                    Assistant(
                        (
                            "PDF failed on {pdf.finding}; source passed. Staged {result.file}: {result.geometry}. No layout edits.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=1),
        ),
        Task(
            "preflight_03",
            (
                (
                    PREFLIGHT,
                    EXPORT,
                    SOURCE_CHECK,
                    Assistant(
                        (
                            "Source failed on {artwork.finding}: {artwork.layout}. No layout edits or re-export.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
        Task(
            "spec_lookup",
            (
                (
                    User(
                        (
                            "Before I start laying out {job}, what's the finished size, minimum safe clearance and effective resolution target?",
                            "Pull the print spec for poster {job}: trim, safe area clearance and required PPI. No need to inspect a file.",
                            "What numbers should the designer work to on {job}? I need the trim, minimum safe margin and effective PPI.",
                        )
                    ),
                    Call("spec", job="{job}"),
                    Assistant(
                        (
                            "{result.spec}: {result.trim} mm trim, at least {result.safe} mm clearance and {result.min_ppi} effective PPI.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "source_readout",
            (
                (
                    User(
                        (
                            "What does the editable poster {revision} measure? No replacement PDF yet.",
                            "Read trim, safe clearance and PPI at intended size for source layout {revision}. Don't inspect the PDF export.",
                            "Check the layout measurements on {revision} itself; this isn't a request to change any file.",
                        )
                    ),
                    Call("source_check", source="{revision}"),
                    Assistant(
                        (
                            "{revision}: {result.layout}. Source preflight: {result.finding}. No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "design_handoff",
            (
                (
                    User(
                        (
                            "Please file a layout ticket for {issue} in editable poster {revision}; don't generate a PDF.",
                            "Queue a source correction on {revision} for {issue}. This is a design handoff, not a re-export.",
                            "Design confirmed {issue} on {revision}. Log that against the editable revision, without changing it yourself.",
                        )
                    ),
                    Call("source_ticket", source="{revision}", issue="{issue}"),
                    Assistant(
                        (
                            "Layout ticket {result.ticket} is queued for {result.issue}; no files changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=2),
        ),
    ),
)

SIMULATIONS = {
    "spec": (direct_case, _spec),
    "export_check": (direct_case, _export_check),
    "source_check": (direct_case, _source_check),
    "reexport": (direct_case, _reexport),
    "source_ticket": (direct_case, _source_ticket),
}
