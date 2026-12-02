"""Explain raw missing-value encodings using the codebook for the exact export."""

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


FIELDS = (
    ("headway", "service_code"),
    ("delays", "route_code"),
    ("cost", "fare_class"),
    ("lanes", "road_type"),
    ("grade", "surface_class"),
    ("speed", "signal_mode"),
    ("clearance", "bridge_class"),
    ("flow", "meter_mode"),
    ("length", "zone_code"),
    ("width", "curb_use"),
)
AREAS = (
    "East",
    "West",
    "North",
    "South",
    "Harbor",
    "Upland",
    "Valley",
    "Hill",
    "Central",
    "River",
)
SENTINELS = (-99, -9, -8, -1, 0, 97, 98, 99, 999)
OUTCOMES = ("matches", "literal", "mixed", "wrong_book", "undocumented")


def _fixtures():
    rng = Random(15037)
    refs = iter(rng.sample(range(10000, 99000), 256 * len(OUTCOMES) * 2))
    rows, pins, books = {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    semantics = [
        (area, fields, rev)
        for area in AREAS
        for fields in FIELDS
        for rev in range(2, 9)
    ]
    for outcome in OUTCOMES:
        for area, (field, neighbor), rev in rng.sample(semantics, 256):
            export, pin = f"x{next(refs)}", f"p{next(refs)}"
            release = f"r{rev}"
            number = rng.choice(SENTINELS)
            typed, lookalike = (
                (number, str(number))
                if rng.choice((True, False))
                else (str(number), number)
            )
            distractor = rng.choice([n for n in SENTINELS if n != number])
            if outcome == "mixed":
                values = [typed, lookalike, rng.choice((distractor, str(distractor)))]
            else:
                observed = lookalike if outcome == "literal" else typed
                if outcome in ("wrong_book", "undocumented"):
                    observed = rng.choice((typed, lookalike))
                values = [observed, distractor, str(distractor)]
            rng.shuffle(values)
            meaning = rng.choice(
                ("not measured", "not applicable", "not reported", "reading suppressed")
            )
            other_release = f"r{(rev - 2 + rng.choice((-1, 1))) % 7 + 2}"
            book = {
                "release": other_release if outcome == "wrong_book" else release,
                "other": {
                    "column": neighbor,
                    "value": typed,
                    "means": rng.choice(
                        (
                            "legacy class",
                            "manual mode",
                            "default category",
                            "miscellaneous",
                        )
                    ),
                },
            }
            if outcome != "undocumented":
                book.update(missing=typed, means=meaning)
            else:
                book["rule"] = "column not documented"
            rows[export] = {
                "field": field,
                "area": area,
                "pin": pin,
                "sample": {"pin": pin, "values": values},
                "counts": {
                    "null_cells": rng.randint(0, 32),
                    "rows": rng.randint(180, 5000),
                },
                "notes": {
                    "scope": f"{area} {field} {release}",
                    "type_policy": rng.choice(
                        (
                            "types retained on import",
                            "sentinels matched by value and type",
                        )
                    ),
                    "custodian": rng.choice(
                        ("surveys", "transport", "public works", "statistics")
                    ),
                },
            }
            pins[pin] = {"release": release}
            books[pin, release, field] = book
            pools[outcome].append(export)
    return rows, pins, books, pools


ROWS, PINS, BOOKS, POOLS = _fixtures()


def _sample(export, column):
    row = ROWS[export]
    return row["sample"] if row["field"] == column else {"error": "column not sampled"}


def _pin(pin):
    return PINS[pin]


def _book(pin, release, column):
    return BOOKS.get(
        (pin, release, column), {"error": "no book indexed under this request"}
    )


def _counts(export, column):
    row = ROWS[export]
    return row["counts"] if row["field"] == column else {"error": "column not profiled"}


def _notes(export):
    return ROWS[export]["notes"]


def _cases(rng, count, *, outcome):
    for export in rng.sample(POOLS[outcome], count):
        row = ROWS[export]
        yield {
            "export": export,
            "column": row["field"],
            "area": row["area"],
            "pin": row["pin"],
        }


AUDIT = User(
    (
        "For {area} export {export}, reconcile the {column} sample with the exact release's missing-value rules. No edits.",
        "Which values in {export}'s {column} sample mean missing? Use the codebook for the actual {area} release.",
        "Check how {column} encodes missingness in the sample from {area} export {export}. Leave the data alone.",
    )
)
SAMPLE = Call("sample", save_as="sample", export="{export}", column="{column}")
PIN = Call("pin", save_as="pin_record", pin="{sample.pin}")
BOOK = Call(
    "book",
    save_as="book",
    pin="{sample.pin}",
    release="{pin_record.release}",
    column="{column}",
)
NEIGHBOR = " In {book.other.column}, {book.other.value!r} is a category ({book.other.means}), not missing."
FINDINGS = {
    "matches": "The sample's {book.missing!r} means {book.means} in {column}."
    + NEIGHBOR,
    "literal": "The {column} rule applies only to {book.missing!r}. The sample has its other-type spelling, so it doesn't match."
    + NEIGHBOR,
    "mixed": "Both spellings occur, but only {book.missing!r} means {book.means} in {column}."
    + NEIGHBOR,
    "wrong_book": "The export uses {pin_record.release}; the retrieved book says {book.release}. I can't verify the missing encoding with that book.",
    "undocumented": "The exact book has no {column} rule. A code in {book.other.column} doesn't establish what it means in {column}.",
}


def _audit(outcome):
    return Task(
        f"audit_{outcome}",
        ((AUDIT, SAMPLE, PIN, BOOK, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply, outcome):
    return Task(
        f"read_{tool}",
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _tool(id, names, descriptions, *parameters):
    return Tool(
        id, names, descriptions, tuple(Parameter(names) for names in parameters)
    )


EXPORT = ("export", "extract_id")
COLUMN = ("column", "field")
PIN_ID = ("pin", "input_record")
SCHEMA = Schema(
    "research_data_dictionary_missingness_reconciliation",
    (
        _tool(
            "sample",
            ("raw_column_sample", "peek_export_cells"),
            (
                "Read typed sample cells and their input pin.",
                "Get raw example values from an export.",
            ),
            EXPORT,
            COLUMN,
        ),
        _tool(
            "pin",
            ("release_pin", "export_source_revision"),
            (
                "Read the exact release from an input pin.",
                "Resolve a pinned source revision.",
            ),
            PIN_ID,
        ),
        _tool(
            "book",
            ("archived_column_codebook", "read_release_rules"),
            (
                "Read column rules from a release codebook.",
                "Get the archived encoding rules for a pinned release.",
            ),
            PIN_ID,
            ("release", "revision"),
            COLUMN,
        ),
        _tool(
            "counts",
            ("count_raw_null_cells", "column_storage_counts"),
            (
                "Read the null count, excluding coded values.",
                "Get stored-null and row totals.",
            ),
            EXPORT,
            COLUMN,
        ),
        _tool(
            "notes",
            ("export_handling_notes", "read_import_memo"),
            (
                "Read the import memo and its custodian.",
                "Show export handling notes, not code definitions.",
            ),
            EXPORT,
        ),
    ),
    (
        *(_audit(outcome) for outcome in OUTCOMES),
        _lookup(
            "sample",
            (
                "Show the raw typed values for {column} in {area} export {export}.",
                "Read a sample of {export}'s {column} cells as stored.",
                "Give me the {column} sample from {export}, without interpreting it.",
            ),
            Call("sample", export="{export}", column="{column}"),
            "Raw sample: {result.values}.",
            "mixed",
        ),
        _lookup(
            "pin",
            (
                "Which data release is recorded on input pin {pin} for {area} {column}?",
                "Look up the source release bound to {pin}.",
                "Resolve exact release from input record {pin}.",
            ),
            Call("pin", pin="{pin}"),
            "The input pin records {result.release}.",
            "matches",
        ),
        _lookup(
            "counts",
            (
                "Count actual stored nulls in {export}'s {column}; exclude encoded sentinels.",
                "Show the null-cell total for {area} export {export}, column {column}.",
                "How many {column} cells in {export} are stored as null, before decoding?",
            ),
            Call("counts", export="{export}", column="{column}"),
            "{result.null_cells} stored nulls across {result.rows} rows.",
            "literal",
        ),
        _lookup(
            "notes",
            (
                "Read the import memo for {area} export {export}.",
                "Who maintains the handling notes for {export}, and what do they say?",
                "Show export {export}'s import handling notes, not the codebook.",
            ),
            Call("notes", export="{export}"),
            "{result.type_policy}. Custodian: {result.custodian}.",
            "undocumented",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "sample": (direct_case, _sample),
    "pin": (direct_case, _pin),
    "book": (direct_case, _book),
    "counts": (direct_case, _counts),
    "notes": (direct_case, _notes),
}
