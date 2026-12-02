import csv
from functools import partial
from io import StringIO
import json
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


FORMATS = {
    "csv": "Unique headers (later duplicates get _2, etc.); nested cells become blank.",
    "object-json": "One unique key per header; later duplicate columns are omitted. Retained values can be nested.",
    "row-json": "Separate ordered headers and row arrays preserve duplicate headers and nested cells.",
}


def _profile(headers, row):
    return {
        "headers": "|".join(headers),
        "nested": ",".join(
            str(i) for i, value in enumerate(row, 1) if isinstance(value, (list, dict))
        )
        or "none",
    }


def _column_names(headers):
    used = set()
    for name in headers:
        unique = name
        suffix = 2
        while unique in used:
            unique = f"{name}_{suffix}"
            suffix += 1
        used.add(unique)
        yield unique


def _build_tables():
    rng = Random(9346)
    sources, copies = {}, {}
    for _ in range(140):
        table, copy, revision = (f"{rng.randrange(16**10):010x}" for _ in range(3))
        headers = rng.sample(("sku", "units", "notes", "area", "flag", "route"), 3)
        row = [
            str(rng.randint(2, 60)),
            rng.choice(("red", "blue", "green")),
            str(rng.randint(2, 60)),
        ]
        if rng.random() < 0.6:
            headers[2] = headers[rng.randrange(2)]
        for column in rng.sample(range(3), rng.choice((0, 0, 1, 1, 2))):
            value = row[column]
            row[column] = rng.choice(([value, "hold"], {"value": value}))
        sources[table] = (revision, tuple(headers), tuple(row), copy)
        # An independently retained copy may have been changed after export.
        drift = rng.choice(("none", "none", "header", "cell"))
        if drift == "header":
            headers[0] += "_edit"
        elif drift == "cell":
            nested = [
                i for i, value in enumerate(row) if isinstance(value, (list, dict))
            ]
            if nested:
                i = rng.choice(nested)
                row[i] = json.dumps(row[i], separators=(",", ":"))
            else:
                row[1] = [row[1]]
        copies[copy] = json.dumps({"headers": headers, "rows": [row]})
    return sources, copies


SOURCES, COPIES = _build_tables()


def _scan(table):
    revision, headers, row, _ = SOURCES[table]
    return {"rev": revision, **_profile(headers, row)}


def _format(destination):
    return FORMATS[destination]


def _assess(headers, nested, destination):
    if destination not in FORMATS:
        return {"error": "Unsupported export format"}
    names = headers.split("|")
    losses = []
    if destination == "csv":
        losses.extend(
            f"column {i} ({old}) renamed to {new}"
            for i, (old, new) in enumerate(zip(names, _column_names(names)), 1)
            if old != new
        )
        if nested != "none":
            losses.append(f"nested cells in column(s) {nested} replaced with blanks")
    elif destination == "object-json":
        losses.extend(
            f"column {i} ({name}) and its values omitted"
            for i, name in enumerate(names, 1)
            if name in names[: i - 1]
        )
    if losses:
        return {"loss": "; ".join(losses), "safe": "row-json"}
    return {"loss": "none"}


def _export(table, revision, destination):
    if destination not in FORMATS:
        return {"error": "Unsupported export format"}
    current, headers, row, _ = SOURCES[table]
    if revision != current:
        return {"error": "Source revision changed"}
    if destination == "csv":
        stream = StringIO()
        writer = csv.writer(stream)
        writer.writerow(_column_names(headers))
        writer.writerow(
            None if isinstance(value, (list, dict)) else value for value in row
        )
        data = stream.getvalue()
    elif destination == "object-json":
        first = {}
        for name, value in zip(headers, row):
            first.setdefault(name, value)
        data = json.dumps([first])
    else:
        data = json.dumps({"headers": headers, "rows": [row]})
    return {"artifact": f"{table}.{destination}", "bytes": len(data.encode())}


def _readback(copy):
    payload = json.loads(COPIES[copy])
    return _profile(payload["headers"], payload["rows"][0])


def _cases(rng, count, *, lossy=None, matching=None):
    pool = []
    for table, (_, headers, row, copy) in SOURCES.items():
        profile = _profile(headers, row)
        if matching is not None and matching != (profile == _readback(copy)):
            continue
        for destination in FORMATS:
            has_loss = _assess(**profile, destination=destination)["loss"] != "none"
            if lossy is None or lossy == has_loss:
                pool.append(
                    {
                        "table": table,
                        "copy": copy,
                        "destination": destination,
                        **profile,
                    }
                )
    yield from (rng.choice(pool) for _ in range(count))


TABLE = Parameter(("table", "table_ref"))
FORMAT = Parameter(("destination", "output_format"))
SCAN = Call("scan", save_as="source", table="{table}")
ASSESS = Call(
    "assess",
    save_as="report",
    headers="{source.headers}",
    nested="{source.nested}",
    destination="{destination}",
)
EXPORT = Call(
    "export",
    save_as="exported",
    table="{table}",
    revision="{source.rev}",
    destination="{destination}",
)
SAFE_EXPORT = Call(
    "export",
    save_as="exported",
    table="{table}",
    revision="{source.rev}",
    destination="{report.safe}",
)
READBACK = Call("readback", save_as="saved", copy="{copy}")
GUARDED = User(
    (
        "Export {table} as {destination} only if it preserves duplicate headers and nested cells. Otherwise tell me the exact losses and wait.",
        "I'd like a {destination} copy of {table}, but save it only if header names and nested values survive. If not, explain what would change before doing anything.",
        "Check header and nested-cell fidelity for {table} to {destination}. Go ahead only if neither would be lost or altered.",
    )
)
SAFE_PREFERENCE = User(
    (
        "Save {table} as {destination} if it preserves headers and nested values. If it doesn't, choose a format that does and save that instead.",
        "I prefer {destination} for {table}, but preserving repeated headers and nested cells matters more. You may export in a lossless alternative.",
        "Export {table} without changing headers or nested cells. Try {destination} first; you're authorized to switch formats if needed.",
    )
)
VERIFY = User(
    (
        "Check the saved row-json copy {copy} against source {table}: do the ordered headers and the nested-cell column positions match?",
        "Audit {copy} against {table}. Read the saved file itself and compare header order and which columns still have nested cells.",
        "Does saved row-json copy {copy} preserve the header sequence and nested-cell positions of {table}? Read both, without rewriting either.",
    )
)

SCHEMA = Schema(
    "table_format_loss_assessment",
    (
        Tool(
            "scan",
            ("scan_table_shape", "profile_source"),
            (
                "Read revision, ordered headers and one-based nested-cell columns.",
                "Inspect source header order and positions with nested cells; include revision.",
            ),
            (TABLE,),
        ),
        Tool(
            "format",
            ("format_support", "format_constraints"),
            (
                "Read header and nested-cell rules for csv, object-json or row-json.",
                "Describe what the selected export format preserves.",
            ),
            (FORMAT,),
        ),
        Tool(
            "assess",
            ("assess_loss", "check_table_fidelity"),
            (
                "List exact header/nested losses from pipe-separated headers and nested column indices (or none).",
                "Predict renames, drops and flattening for the header sequence and nested column list.",
            ),
            (
                Parameter(("headers", "header_sequence")),
                Parameter(("nested", "nested_columns")),
                FORMAT,
            ),
        ),
        Tool(
            "export",
            ("export_table_copy", "write_local_table"),
            (
                "Serialize the specified source revision to a local copy; requires permission for any loss.",
                "Create the chosen format from the scanned revision after any losses are approved.",
            ),
            (TABLE, Parameter(("revision", "source_revision")), FORMAT),
        ),
        Tool(
            "readback",
            ("read_saved_shape", "profile_row_copy"),
            (
                "Parse a saved row-json copy; read its ordered headers and nested-cell columns.",
                "Inspect existing row-json bytes, not the writer's receipt.",
            ),
            (Parameter(("copy", "artifact_ref")),),
        ),
    ),
    (
        Task(
            "guard_passes",
            (
                (
                    GUARDED,
                    SCAN,
                    ASSESS,
                    EXPORT,
                    Assistant(
                        (
                            "Saved {exported.artifact} without header or nested-cell losses.",
                        )
                    ),
                ),
            ),
            partial(_cases, lossy=False),
        ),
        Task(
            "guard_blocks",
            (
                (
                    GUARDED,
                    SCAN,
                    ASSESS,
                    Assistant(
                        (
                            "Not exported. {report.loss}. Should I use {report.safe} to preserve those details?",
                        )
                    ),
                ),
            ),
            partial(_cases, lossy=True),
        ),
        Task(
            "preference_kept",
            (
                (
                    SAFE_PREFERENCE,
                    SCAN,
                    ASSESS,
                    EXPORT,
                    Assistant(
                        (
                            "Saved {exported.artifact} in your preferred format; the header and nested-cell checks passed.",
                        )
                    ),
                ),
            ),
            partial(_cases, lossy=False),
        ),
        Task(
            "preference_switched",
            (
                (
                    SAFE_PREFERENCE,
                    SCAN,
                    ASSESS,
                    SAFE_EXPORT,
                    Assistant(
                        (
                            "Saved {exported.artifact} instead: in {destination}, {report.loss}.",
                        )
                    ),
                ),
            ),
            partial(_cases, lossy=True),
        ),
        Task(
            "consent_after_review",
            (
                (
                    User(
                        (
                            "Assess {table} as {destination} and tell me what would be lost. Don't export until I approve.",
                            "Before making a {destination} copy of {table}, show me the exact losses and wait for permission.",
                            "Check {table} for losses in {destination}. This is assessment only until I say to save it.",
                        )
                    ),
                    SCAN,
                    ASSESS,
                    Assistant(
                        (
                            "{report.loss}. May I export {destination} with those changes?",
                        )
                    ),
                    User(
                        (
                            "Yes, I accept those losses. Export it in {destination}.",
                            "Go ahead with the {destination} copy and the changes you listed.",
                            "I approve the listed changes; save the {destination} copy now.",
                        )
                    ),
                    EXPORT,
                    Assistant(("Saved {exported.artifact} with the agreed changes.",)),
                ),
            ),
            partial(_cases, lossy=True),
        ),
        Task(
            "rules_only",
            (
                (
                    User(
                        (
                            "Does {destination} support duplicate headers and nested cells? I haven't picked a source yet.",
                            "Read the header and nested-value constraints for {destination}. Don't export anything.",
                            "What does {destination} do with repeated column names and list or object values?",
                        )
                    ),
                    Call("format", destination="{destination}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_saved_only",
            (
                (
                    User(
                        (
                            "Read saved row-json copy {copy}. Which headers and nested-cell column positions are actually present?",
                            "Show the header sequence and nested columns written in {copy}; don't look at the source.",
                            "Inspect the bytes of saved copy {copy} for ordered headers and nested-cell positions.",
                        )
                    ),
                    READBACK,
                    Assistant(
                        (
                            "Saved headers: {saved.headers}; nested columns: {saved.nested}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_match",
            (
                (
                    VERIFY,
                    SCAN,
                    READBACK,
                    Assistant(
                        (
                            "They match on both checks: headers {saved.headers}; nested columns {saved.nested}.",
                        )
                    ),
                ),
            ),
            partial(_cases, matching=True),
        ),
        Task(
            "verify_drift",
            (
                (
                    VERIFY,
                    SCAN,
                    READBACK,
                    Assistant(
                        (
                            "The structures differ. Source: {source.headers}; nested columns {source.nested}. Copy: {saved.headers}; nested columns {saved.nested}.",
                        )
                    ),
                ),
            ),
            partial(_cases, matching=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "scan": (direct_case, _scan),
    "format": (direct_case, _format),
    "assess": (direct_case, _assess),
    "export": (direct_case, _export),
    "readback": (direct_case, _readback),
}
